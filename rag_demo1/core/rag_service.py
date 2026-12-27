"""
RAG 检索总结服务
------------------------------------------------------------------
零基础说明：
  这就是"消除幻觉"的关键一步。做法不是让模型自由发挥，而是：
    1. 先把用户问题变成向量，在库里找最像的若干段原文（检索）；
    2. 把"问题 + 这几段原文"一起塞给模型，并在提示词里明确要求
       "只准根据这些原文回答，不够就说不知道"（约束）；
    3. 模型输出的每句结论都能对回原文，用户可以点开出处核对。
  检索不到任何相关片段时，这里直接返回"未检索到"，连模型都不调，
  从源头堵住"编一个答案"的可能。
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

import config
from core.kb_store import get_kb_manager
from core.model_factory import get_chat_model


class RagService:
    def __init__(self):
        self.kb = get_kb_manager()
        self.summarize_prompt = PromptTemplate.from_template(
            config.read_prompt("rag_summarize_prompt.txt")
        )
        self.report_prompt = PromptTemplate.from_template(
            config.read_prompt("report_prompt.txt")
        )

    # ---------------- 检索 ----------------
    def retrieve(self, kb_ids: list[str], query: str, k: int | None = None) -> list[dict]:
        if not kb_ids:
            return []
        return self.kb.search(kb_ids, query, k=k)

    # ---------------- 上下文裁剪（第一层"压缩"） ----------------
    def build_context(self, hits: list[dict]) -> tuple[str, list[dict]]:
        """
        把检索结果拼成给模型看的资料块，同时控制总长度：
          - 每条片段最多留 MAX_SNIPPET_CHARS 字（超长的原文里，
            模型真正用到的往往只有前面一部分）；
          - 全部片段加起来不超过 MAX_CONTEXT_CHARS 字。
        这一步纯字符串处理，不花 token，能有效避免"资料一多、提示词爆掉、
        模型开始自由发挥"的问题。注意：只裁剪喂给模型的内容，向量库里的切片一个都不动。
        """
        # 把每个资料块拼成完整字符串再算长度，保证加入分隔符后总长仍 <= MAX_CONTEXT_CHARS。
        parts: list[str] = []
        sources: list[dict] = []
        used = 0
        MAX_TOTAL = config.MAX_CONTEXT_CHARS
        MIN_KEEP = getattr(config, "MIN_SNIPPET_KEEP", 80)

        for index, hit in enumerate(hits, start=1):
            content = hit["content"].strip().replace("\n\n", "\n")
            if len(content) > config.MAX_SNIPPET_CHARS:
                content = content[: config.MAX_SNIPPET_CHARS]
            meta = hit.get("metadata", {})
            filename = meta.get("filename") or meta.get("source") or "未知文件"
            page = int(meta.get("page") or 0)
            location = f"{filename} 第{page}页" if page else filename
            header = f"【资料{index}】（来源：{location}，相关度 {hit['score']:.2f}）\n"

            sep = "\n" if parts else ""     # 与已有内容之间的分隔
            suffix = "……（后文略）"
            available = MAX_TOTAL - used - len(sep) - len(header) - len(suffix)
            if available < MIN_KEEP:
                # 预算不足一段的最小正文时跳过本段，继续尝试后面的短片段
                continue
            if len(content) > available:
                snippet = content[:available] + suffix
            else:
                snippet = content
            block = f"{sep}{header}{snippet}"
            parts.append(block)
            used += len(sep) + len(block)
            sources.append(
                {
                    "index": index,
                    "filename": filename,
                    "page": page,
                    "location": location,
                    "score": round(hit["score"], 3),
                    "snippet": snippet[:200],
                }
            )

        return "".join(parts), sources

    # ---------------- 问答（供 Agent 工具调用） ----------------
    def answer(self, query: str, kb_ids: list[str], k: int | None = None) -> dict:
        """返回 {"answer": 文本, "sources": [...], "hit_count": n}"""
        hits = self.retrieve(kb_ids, query, k=k)

        if not hits:
            return {
                "answer": (
                    "知识库中未检索到与该问题相关的资料。"
                    "建议换用更具体的关键词，确认相关文件已上传到当前知识库，"
                    "或切换到「全部知识库」范围再试一次。"
                ),
                "sources": [],
                "hit_count": 0,
            }

        context, sources = self.build_context(hits)
        chain = self.summarize_prompt | get_chat_model() | StrOutputParser()
        answer = chain.invoke({"input": query, "context": context})
        return {"answer": answer.strip(), "sources": sources, "hit_count": len(hits)}

    # ---------------- 报告撰写 ----------------
    def write_report(self, topic: str, hits: list[dict]) -> str:
        """根据检索结果写一份 Markdown 报告（PDF 转换在 report_pdf 模块做）。"""
        from datetime import datetime

        context, _ = self.build_context(hits)
        chain = self.report_prompt | get_chat_model(temperature=0.3) | StrOutputParser()
        return chain.invoke(
            {
                "topic": topic,
                "context": context or "（没有检索到有效资料）",
                "now": datetime.now().strftime("%Y年%m月%d日 %H:%M"),
            }
        ).strip()


if __name__ == "__main__":
    # 自测：先用 core.kb_store 建一个库并入库，再把 kb_id 填到下面
    service = RagService()
    kbs = service.kb.list_knowledge_bases()
    if kbs:
        result = service.answer("项目代号是什么", [kbs[0]["id"]])
        print("回答：", result["answer"])
        print("出处：", result["sources"])
