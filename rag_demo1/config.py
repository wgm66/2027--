"""
全局配置中心
------------------------------------------------------------------
零基础说明：
  这个文件相当于整个项目的"总控台"。所有可调参数（用哪个模型、切多大块、
  检索几条、什么时候压缩记忆）都集中写在这里，改这一个文件就能调整系统行为，
  不需要去各个 py 文件里翻找。
  路径统一从本文件所在目录推导（BASE_DIR），所以整个文件夹拷到别的电脑上
  也能正常跑，不会出现"路径写死导致找不到文件"的问题。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------- 路径 ----------
BASE_DIR = Path(__file__).resolve().parent          # 项目根目录：.../rag_demo1
DATA_DIR = BASE_DIR / "data"                        # 所有运行数据
KB_ROOT = DATA_DIR / "knowledge_bases"              # 各知识库目录（向量库 + 原件 + 清单）
REPORT_DIR = DATA_DIR / "reports"                   # 导出的 PDF 报告
HISTORY_DIR = BASE_DIR / "chat_history"             # 会话记录
ARCHIVE_DIR = HISTORY_DIR / "archive"               # 被压缩归档的旧会话（gzip）
LOG_DIR = BASE_DIR / "logs"                         # 日志
PROMPT_DIR = BASE_DIR / "prompts"                   # 提示词文本

# 首次运行时自动创建这些目录，避免"目录不存在"报错
for _d in (DATA_DIR, KB_ROOT, REPORT_DIR, HISTORY_DIR, ARCHIVE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- 读取 .env 密钥 ----------
# load_dotenv 会把 .env 里的 KEY=VALUE 读进环境变量，后面的代码就能用 os.getenv 取
load_dotenv(BASE_DIR / ".env")

# ---------- 模型配置 ----------
# LLM_PROVIDER 决定走哪家模型：
#   dashscope —— 阿里云通义千问（默认，和 rag_2 一致）
#   openai    —— 任何 OpenAI 兼容接口（DeepSeek / Kimi / GPT / 本地 vLLM …）
#   ollama    —— 本地 Ollama 模型（保密要求更高时用）
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "dashscope").strip().lower()

CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "qwen-max")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))   # 0 最严谨、1 最发散；查资料建议 0.2

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 嵌入模型一次最多能送多少段文本（DashScope 限制 10 条/次，包装层会自动分批）
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))

# ---------- 文件与分块 ----------
ALLOWED_FILE_TYPES = ["pdf", "docx", "txt", "md"]   # 允许入库的格式（Word 只支持 .docx）
MAX_UPLOAD_MB = 300             # 单个文件大小上限（MB），需与 .streamlit/config.toml 的 maxUploadSize 一致
DEFAULT_CHUNK_SIZE = 800        # 每块最多多少字，太大检索不准，太小丢上下文
DEFAULT_CHUNK_OVERLAP = 120     # 相邻块重叠字数，防止一句话被切断
CHUNK_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", " ", ""]

# ---------- 扫描件 OCR（云端） ----------
# 电子版 PDF 有文字层，正常解析即可；扫描件每页是图片，需要"看图识字"。
# 这里复用 DashScope 的 qwen-vl-ocr 模型，和聊天模型同一个 Key。
OCR_ENABLED = os.getenv("OCR_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
OCR_MODEL_NAME = os.getenv("OCR_MODEL_NAME", "qwen-vl-ocr")
OCR_MIN_TEXT_CHARS = 20         # 一页文字少于这个字数，就当作"没有文字层"，交给 OCR
OCR_DPI = 200                   # 渲染成图片的清晰度，200 对中文文档足够
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "200"))   # 单个文件最多识别多少页，防止超长扫描件费用失控

# ---------- 检索 ----------
TOP_K = 6                       # 默认召回几条片段
SCORE_THRESHOLD = 0.15          # 相关度低于这个分数直接丢弃，避免"硬凑资料"导致幻觉
MAX_CONTEXT_CHARS = 6000        # 单轮拼进提示词的资料总字数上限（第一层压缩）
MAX_SNIPPET_CHARS = 1200        # 单条片段最多保留多少字
MIN_SNIPPET_KEEP = 80           # 预算不足时，本段至少还能保留多少正文字符才值得放进上下文

# ---------- 记忆与压缩（第二、三层压缩，只压对话，不压向量库） ----------
MEMORY_MAX_MESSAGES = 16        # 会话超过多少条就触发压缩
MEMORY_MAX_CHARS = 4000         # 或累计字数超过这个值也触发
MEMORY_KEEP_RECENT = 6          # 压缩时最近几条原文保留不动
MEMORY_PROMPT_CHAR_BUDGET = 2400  # 每次喂给模型的"历史对话"字符预算
SUMMARY_MAX_CHARS = 300         # 压缩后的摘要长度上限
ARCHIVE_MAX_MB = 20             # 归档目录总大小上限，超过就删最旧的
ARCHIVE_RETENTION_DAYS = 30     # 归档保留天数

# ---------- 界面 ----------
APP_TITLE = "SG-agent"
APP_ICON = "📚"
DEFAULT_KB_NAME = "我的知识库"

# ---------- PDF ----------
PDF_FONT_NAME = "STSong-Light"  # reportlab 内置中文字体，无需安装系统字体
PDF_TITLE_FALLBACK = "知识库问答报告"


def prompt_path(name: str) -> Path:
    """根据文件名取 prompts 目录下的完整路径。"""
    return PROMPT_DIR / name


def read_prompt(name: str) -> str:
    """读取提示词文本；文件缺失时给出明确报错，避免模型拿到空提示词乱答。"""
    p = prompt_path(name)
    if not p.exists():
        raise FileNotFoundError(f"提示词文件不存在：{p}")
    return p.read_text(encoding="utf-8")


def describe_model() -> str:
    """给界面显示用的模型说明，例如 "qwen-max · 通义千问(DashScope)"。"""
    if LLM_PROVIDER == "dashscope":
        return f"{CHAT_MODEL_NAME} · 通义千问(DashScope)"
    if LLM_PROVIDER == "openai":
        return f"{CHAT_MODEL_NAME} · OpenAI 兼容接口"
    if LLM_PROVIDER == "ollama":
        return f"{CHAT_MODEL_NAME} · 本地 Ollama"
    return f"{CHAT_MODEL_NAME} · {LLM_PROVIDER}"
