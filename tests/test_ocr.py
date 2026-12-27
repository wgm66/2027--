"""core/ocr.py 离线测试：不访问 DashScope，只测开关、解析与失败路径。"""
from __future__ import annotations

import sys
import types

import pytest

from core import ocr

pytestmark = pytest.mark.unit


class TestAvailability:
    def test_disabled(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", False)
        assert ocr.is_available() is False

    def test_enabled_requires_dashscope_key(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", True)
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "dashscope")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "")
        assert ocr.is_available() is False
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "sk-test")
        assert ocr.is_available() is True

    def test_enabled_other_provider(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", True)
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "openai")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "sk-test")
        assert ocr.is_available() is False


class TestImageOcr:
    def test_unavailable_returns_empty(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", False)
        assert ocr.ocr_image_png(b"png") == ""

    def test_success_response_parsed(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", True)
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "dashscope")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "sk-test")

        class FakeResp:
            status_code = 200
            output = types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=[{"ocr_result": {"processed_text": "识别文字"}}])
                    )
                ]
            )

        calls = {}

        class FakeMM:
            @staticmethod
            def call(**kwargs):
                calls.update(kwargs)
                return FakeResp()

        fake_mod = types.ModuleType("dashscope")
        fake_mod.MultiModalConversation = FakeMM
        monkeypatch.setitem(sys.modules, "dashscope", fake_mod)

        text = ocr.ocr_image_png(b"fake-png-bytes")
        assert text == "识别文字"
        assert calls["model"] == tmp_config.OCR_MODEL_NAME
        assert calls["api_key"] == "sk-test"

    def test_non_200_returns_empty(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", True)
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "dashscope")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "sk-test")

        class FakeMM:
            @staticmethod
            def call(**kwargs):
                return types.SimpleNamespace(status_code=500)

        fake_mod = types.ModuleType("dashscope")
        fake_mod.MultiModalConversation = FakeMM
        monkeypatch.setitem(sys.modules, "dashscope", fake_mod)
        assert ocr.ocr_image_png(b"x") == ""

    def test_exception_returns_empty(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", True)
        monkeypatch.setattr(tmp_config, "LLM_PROVIDER", "dashscope")
        monkeypatch.setattr(tmp_config, "DASHSCOPE_API_KEY", "sk-test")

        class FakeMM:
            @staticmethod
            def call(**kwargs):
                raise RuntimeError("boom")

        fake_mod = types.ModuleType("dashscope")
        fake_mod.MultiModalConversation = FakeMM
        monkeypatch.setitem(sys.modules, "dashscope", fake_mod)
        assert ocr.ocr_image_png(b"x") == ""


class TestPdfPages:
    def test_no_indexes_or_unavailable(self, monkeypatch, tmp_config):
        monkeypatch.setattr(tmp_config, "OCR_ENABLED", False)
        assert ocr.ocr_pdf_pages(b"%PDF", [0]) == {}
