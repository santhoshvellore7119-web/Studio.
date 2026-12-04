import difflib
import re
from typing import Dict, Any, List


class ScriptDiffEngine:
    """Analyzes differences between AI-generated script and creator's final version to extract preference signals."""

    def compute_diff(self, original_text: str, edited_text: str) -> Dict[str, Any]:
        """Compute structured diff, word-level changes, and edit similarity ratio."""
        seq = difflib.SequenceMatcher(None, original_text, edited_text)
        similarity_ratio = round(seq.ratio(), 3)

        orig_lines = [line.strip() for line in original_text.splitlines() if line.strip()]
        edit_lines = [line.strip() for line in edited_text.splitlines() if line.strip()]

        differ = difflib.Differ()
        diff = list(differ.compare(orig_lines, edit_lines))

        deleted_elements = []
        added_elements = []

        for line in diff:
            if line.startswith("- "):
                clean = line[2:].strip()
                if len(clean) > 10:
                    deleted_elements.append(clean)
            elif line.startswith("+ "):
                clean = line[2:].strip()
                if len(clean) > 10:
                    added_elements.append(clean)

        # Detect hook modification specifically
        orig_hook = self._extract_first_hook(original_text)
        edit_hook = self._extract_first_hook(edited_text)
        hook_modified = orig_hook != edit_hook

        return {
            "similarity_ratio": similarity_ratio,
            "is_significantly_edited": similarity_ratio < 0.95,
            "hook_modified": hook_modified,
            "original_hook": orig_hook,
            "edited_hook": edit_hook,
            "added_count": len(added_elements),
            "deleted_count": len(deleted_elements),
            "added_samples": added_elements[:3],
            "deleted_samples": deleted_elements[:3],
        }

    def _extract_first_hook(self, text: str) -> str:
        clean = re.sub(r"\[.*?\]", "", text)
        clean = re.sub(r"###.*?\n", "", clean).strip()
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        return lines[0] if lines else ""

    def extract_preference_pairs(
        self,
        prompt: str,
        original_text: str,
        edited_text: str,
        language: str = "en"
    ) -> List[Dict[str, str]]:
        """Extract explicit chosen vs rejected training pairs for DPO/ORPO fine-tuning."""
        diff_info = self.compute_diff(original_text, edited_text)
        pairs = []

        if diff_info["hook_modified"] and diff_info["edited_hook"] and diff_info["original_hook"]:
            pairs.append({
                "prompt": f"Write a high-retention hook for YouTube video: {prompt}",
                "chosen": diff_info["edited_hook"],
                "rejected": diff_info["original_hook"],
                "language": language,
                "source": "creator_hook_revision"
            })

        for added, deleted in zip(diff_info["added_samples"], diff_info["deleted_samples"]):
            pairs.append({
                "prompt": f"Deliver this script beat with high viewer retention: {prompt}",
                "chosen": added,
                "rejected": deleted,
                "language": language,
                "source": "creator_sentence_revision"
            })

        return pairs
