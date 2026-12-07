"""Tests for shared user-input normalization and CLI exit commands."""

import unittest

from app.utils.input_normalizer import is_exit_command, normalize_for_matching, normalize_user_input


class InputNormalizerTests(unittest.TestCase):
    def test_trims_whitespace_and_trailing_semicolons(self) -> None:
        self.assertEqual(normalize_user_input("  PET-CT 查询；  "), "PET-CT 查询")
        self.assertEqual(normalize_user_input("question;;;；"), "question")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(normalize_for_matching("  ExIt； "), "exit")

    def test_supported_exit_commands(self) -> None:
        for command in ("exit", "exit;", "exit；", "quit", "q", "退出", "  QUIT； "):
            with self.subTest(command=command):
                self.assertTrue(is_exit_command(command))

    def test_regular_input_is_not_exit_command(self) -> None:
        self.assertFalse(is_exit_command("SUVmax 是什么？"))
