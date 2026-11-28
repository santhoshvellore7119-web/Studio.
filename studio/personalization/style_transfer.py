import json
from pathlib import Path
from typing import Dict, Any, List
from studio.config import settings
from studio.database.models import CreatorProfile


class StyleTransferInjector:
    """Injects learned Creator Style DNA into script prompts and exports Ollama Modelfiles."""

    def build_personalized_prompt_context(self, profile: CreatorProfile) -> str:
        """
        Builds strict prompt grounding based on the creator's exact profile.
        Forces the model to adopt their voice 'to a T' and forbids phrases they dislike.
        """
        signatures = json.loads(profile.signature_catchphrases or "[]")
        forbidden = json.loads(profile.forbidden_words or "[]")

        sig_text = ", ".join(f'"{s}"' for s in signatures[:6])
        forbid_text = ", ".join(f'"{f}"' for f in forbidden[:10])

        context = (
            f"\n--- [CREATOR PERSONALIZATION DIRECTIVE: MATCH TO A T] ---\n"
            f"You are ghostwriting exclusively for: {profile.display_name} ({profile.channel_handle}).\n"
            f"Custom Channel Niche: {getattr(profile, 'custom_niche', 'Tech & AI')}.\n"
            f"Target Audience: {getattr(profile, 'target_audience', 'Creators & Enthusiasts')}.\n"
            f"Tone of Voice: {getattr(profile, 'tone_of_voice', profile.dialect_style)}.\n"
            f"Target Hook Length: ~{profile.avg_hook_words} words (high punchiness, zero fluff).\n"
            f"Signature Catchphrases to blend naturally: [{sig_text}].\n\n"
            f"STRICT FORBIDDEN CONSTRAINTS (The creator ALWAYS deletes these):\n"
            f"- NEVER use any of these phrases or generic corporate openings: [{forbid_text}].\n"
            f"- Do not use greeting clichés like 'Welcome back' or 'In today's video'.\n"
            f"----------------------------------------------------------\n"
        )
        return context

    def generate_creator_modelfile(self, profile: CreatorProfile) -> str:
        """
        Generates an Ollama Modelfile customized for this specific creator.
        Allows one-command custom model creation: `ollama create <creator_name> -f Modelfile.<creator_name>`
        """
        signatures = json.loads(profile.signature_catchphrases or "[]")
        forbidden = json.loads(profile.forbidden_words or "[]")

        modelfile_content = f"""FROM {settings.ollama_model}
PARAMETER temperature 0.65
PARAMETER top_p 0.90
PARAMETER stop "### END"

SYSTEM \"\"\"You are the personal AI clone of {profile.display_name} ({profile.channel_handle}).
Your primary language is {profile.primary_language}.
Tone: {profile.dialect_style}.
Pacing: Fast, energetic, high-retention.
Opening Hook: ~{profile.avg_hook_words} words.

Signature catchphrases you love:
{json.dumps(signatures, ensure_ascii=False, indent=2)}

Strict forbidden phrases you NEVER say:
{json.dumps(forbidden, ensure_ascii=False, indent=2)}
\"\"\"
"""
        # Save to models directory
        out_file = settings.cache_dir / f"Modelfile.{profile.user_id}"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(modelfile_content)

        return str(out_file)
