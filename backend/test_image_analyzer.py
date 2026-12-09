"""실행: backend 폴더에서 python -m unittest test_image_analyzer -v

Gemini 호출은 모두 모의 객체로 대체하므로 실제 API를 사용하지 않는다.
"""

import base64
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx
from fastapi.testclient import TestClient
from google.genai import errors

import image_analyzer
from ai_analyzer import AnalysisError
from image_analyzer import ImageAnalyzeResponse, decode_image
from main import app

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 32


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def fake_response(**fields) -> SimpleNamespace:
    result = ImageAnalyzeResponse(
        **{
            "suspicionLevel": "UNCERTAIN",
            "observations": [],
            "explanation": "이미지만으로 판단하기 어렵습니다.",
            "recommendation": "다른 각도의 사진을 요청해 보실 수 있습니다.",
            **fields,
        }
    )
    return SimpleNamespace(parsed=result, text=result.model_dump_json(), candidates=[])


class DecodeImageTest(unittest.TestCase):
    def assert_rejected(self, mime_type: str, data: str, status_code: int) -> None:
        with self.assertRaises(AnalysisError) as context:
            decode_image(mime_type, data)
        self.assertEqual(context.exception.status_code, status_code)

    def test_supported_formats(self):
        self.assertEqual(decode_image("image/png", b64(PNG)), PNG)
        self.assertEqual(decode_image("image/jpeg", b64(JPEG)), JPEG)
        self.assertEqual(decode_image("image/webp", b64(WEBP)), WEBP)

    def test_data_url_prefix_is_accepted(self):
        self.assertEqual(decode_image("image/png", "data:image/png;base64," + b64(PNG)), PNG)

    def test_unsupported_mime_type(self):
        self.assert_rejected("image/gif", b64(b"GIF89a" + b"\x00" * 10), 415)

    def test_empty_data(self):
        self.assert_rejected("image/png", "", 400)

    def test_invalid_base64(self):
        self.assert_rejected("image/png", "이건 base64가 아님!!", 400)

    def test_not_an_image(self):
        self.assert_rejected("image/png", b64(b"%PDF-1.7 not an image"), 400)

    def test_mime_type_mismatch(self):
        self.assert_rejected("image/png", b64(JPEG), 400)

    def test_too_large(self):
        too_large = PNG + b"\x00" * (image_analyzer.MAX_IMAGE_BYTES - len(PNG) + 1)
        self.assert_rejected("image/png", b64(too_large), 413)

    def test_max_size_is_allowed(self):
        exact = PNG + b"\x00" * (image_analyzer.MAX_IMAGE_BYTES - len(PNG))
        self.assertEqual(len(decode_image("image/png", b64(exact))), image_analyzer.MAX_IMAGE_BYTES)


class CheckResultTest(unittest.TestCase):
    def test_observations_with_probability_are_removed(self):
        result = image_analyzer._check_result(
            fake_response(
                suspicionLevel="MEDIUM",
                observations=["로고 글자가 뭉개져 있습니다.", "AI 생성 확률이 85%입니다."],
            ).parsed
        )
        self.assertEqual(result.observations, ["로고 글자가 뭉개져 있습니다."])

    def test_medium_without_observations_is_rejected(self):
        with self.assertRaises(AnalysisError):
            image_analyzer._check_result(fake_response(suspicionLevel="HIGH", observations=[]).parsed)

    def test_probability_in_explanation_is_rejected(self):
        with self.assertRaises(AnalysisError):
            image_analyzer._check_result(fake_response(explanation="AI 생성 가능성은 70 퍼센트입니다.").parsed)

    def test_observations_are_limited(self):
        result = image_analyzer._check_result(
            fake_response(suspicionLevel="MEDIUM", observations=["첫째", "둘째", "셋째", "넷째"]).parsed
        )
        self.assertEqual(result.observations, ["첫째", "둘째", "셋째"])

    def test_uncertain_without_observations_is_allowed(self):
        result = image_analyzer._check_result(fake_response().parsed)
        self.assertEqual(result.suspicionLevel, "UNCERTAIN")


class AnalyzeImageEndpointTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def post(self, mime_type: str = "image/png", data: bytes = PNG):
        return self.client.post("/analyze-image", json={"mimeType": mime_type, "data": b64(data)})

    def test_success_returns_structured_result(self):
        response_value = fake_response(suspicionLevel="MEDIUM", observations=["손가락 모양이 부자연스럽습니다."])
        with mock.patch.object(image_analyzer, "_generate_with_retry", return_value=response_value):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"suspicionLevel", "observations", "explanation", "recommendation"})
        self.assertEqual(body["suspicionLevel"], "MEDIUM")

    def test_invalid_input_does_not_call_gemini(self):
        with mock.patch.object(image_analyzer, "_generate_with_retry") as generate:
            response = self.post("image/png", JPEG)
        self.assertEqual(response.status_code, 400)
        self.assertIsInstance(response.json()["detail"], str)
        generate.assert_not_called()

    def test_quota_exceeded_is_retried_then_reported(self):
        quota_error = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        client = mock.Mock()
        client.models.generate_content.side_effect = quota_error
        with mock.patch.object(image_analyzer, "_get_client", return_value=client), mock.patch.object(
            image_analyzer.time, "sleep"
        ):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(client.models.generate_content.call_count, image_analyzer._MAX_ATTEMPTS)

    def test_service_unavailable(self):
        unavailable = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
        with mock.patch.object(image_analyzer, "_generate_with_retry", side_effect=unavailable):
            response = self.post()
        self.assertEqual(response.status_code, 503)

    def test_timeout(self):
        with mock.patch.object(image_analyzer, "_generate_with_retry", side_effect=httpx.ReadTimeout("timeout")):
            response = self.post()
        self.assertEqual(response.status_code, 504)

    def test_image_rejected_by_gemini(self):
        bad_image = errors.ClientError(400, {"error": {"code": 400, "message": "Unable to process input image", "status": "INVALID_ARGUMENT"}})
        with mock.patch.object(image_analyzer, "_generate_with_retry", side_effect=bad_image):
            response = self.post()
        self.assertEqual(response.status_code, 400)

    def test_config_error_is_not_reported_as_bad_image(self):
        bad_config = errors.ClientError(400, {"error": {"code": 400, "message": "Unsupported media_resolution for model", "status": "INVALID_ARGUMENT"}})
        with mock.patch.object(image_analyzer, "_generate_with_retry", side_effect=bad_config):
            response = self.post()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("이미지", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
