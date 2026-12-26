import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import transcriber
from utils import audio_processor


class TranscriptCacheTests(unittest.TestCase):
    def test_repeat_audio_reuses_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = os.path.join(directory, "cached.json")
            segment = transcriber.TranscriptSegment("Hello", 0, 1)
            with patch.object(transcriber, "_transcript_cache_path", return_value=cache), patch.object(
                transcriber, "transcribe_whisper", return_value=[segment]
            ) as whisper:
                first = transcriber.transcribe_all(["audio.wav"])
                second = transcriber.transcribe_all(["audio.wav"])
            self.assertEqual(first, second)
            self.assertEqual(whisper.call_count, 1)

    def test_cache_key_changes_with_audio_or_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            audio.write_bytes(b"first")
            first = transcriber._transcript_cache_path(str(audio))
            audio.write_bytes(b"second")
            second = transcriber._transcript_cache_path(str(audio))
            with patch.object(transcriber, "WHISPER_MODEL", "different-model"):
                third = transcriber._transcript_cache_path(str(audio))
            self.assertNotEqual(first, second)
            self.assertNotEqual(second, third)

    def test_corrupt_cache_retranscribes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cached.json"
            cache.write_text("broken", encoding="utf-8")
            with patch.object(transcriber, "_transcript_cache_path", return_value=str(cache)), patch.object(
                transcriber, "transcribe_whisper", return_value=[transcriber.TranscriptSegment("Hi", 0, 1)]
            ) as whisper:
                result = transcriber.transcribe_all(["audio.wav"])
            self.assertEqual(result[0].text, "Hi")
            whisper.assert_called_once()


class DownloadTests(unittest.TestCase):
    def test_progress_and_final_path(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "recording.wav"
            wav.write_bytes(b"placeholder")
            messages = []
            with patch.object(audio_processor.yt_dlp, "YoutubeDL") as downloader:
                client = downloader.return_value.__enter__.return_value
                client.prepare_filename.return_value = str(wav.with_suffix(".webm"))

                def extract(*args, **kwargs):
                    hook = downloader.call_args.args[0]["progress_hooks"][0]
                    hook({"status": "downloading", "downloaded_bytes": 1024, "total_bytes": 2048})
                    hook({"status": "finished"})
                    return {"id": "recording"}

                client.extract_info.side_effect = extract
                result = audio_processor.download_youtube_audio("https://example.test/video", messages.append)
            self.assertEqual(result, str(wav))
            self.assertTrue(any("50%" in message for message in messages))
            self.assertTrue(any("Audio saved:" in message for message in messages))
            options = downloader.call_args.args[0]
            self.assertEqual(options["postprocessor_args"]["ExtractAudio+ffmpeg_o"],
                             ["-ac", "1", "-ar", "16000"])

    def test_missing_output_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            audio_processor.yt_dlp, "YoutubeDL"
        ) as downloader, patch.object(audio_processor.time, "sleep"):
            client = downloader.return_value.__enter__.return_value
            client.prepare_filename.return_value = os.path.join(directory, "missing.webm")
            with self.assertRaisesRegex(RuntimeError, "expected WAV"):
                audio_processor.download_youtube_audio("https://example.test/video")


if __name__ == "__main__":
    unittest.main()
