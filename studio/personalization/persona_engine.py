import re
import json
import datetime
from typing import List, Dict, Any, Optional
from collections import Counter
from sqlalchemy.orm import Session
from studio.database.models import CreatorProfile, CreatorVoiceSample


class PersonaEngine:
    """Extracts, updates, and preserves individual Creator Style DNA to train models 'to a T'."""

    def get_or_create_profile(self, db: Session, user_id: str = "default_creator") -> CreatorProfile:
        """Fetch existing creator profile or initialize a fresh profile."""
        profile = db.query(CreatorProfile).filter(CreatorProfile.user_id == user_id).first()
        if not profile:
            profile = CreatorProfile(
                user_id=user_id,
                display_name=f"Creator ({user_id})",
                channel_handle=f"@{user_id}",
                custom_niche="Tech & AI Engineering",
                target_audience="Creators, Developers & Tech Enthusiasts",
                tone_of_voice="Conversational, sharp, punchy with colloquial tech slang",
                primary_language="ta",
                dialect_style="Conversational Spoken Tamil / Tanglish with Tech Slang",
                target_wpm=160.0,
                silence_threshold_sec=0.30,
                silence_padding_sec=0.04,
                signature_catchphrases=json.dumps(["வணக்கம் நண்பர்களே", "2026 Reality Test", "நேர்மையா பேசுவோம்", "உண்மை என்னன்னா"]),
                forbidden_words=json.dumps(["இன்றைய காணொளியில்", "Welcome back to another video", "In this video we will discuss", "subscribe பண்ணுங்க right now"]),
                avg_hook_words=12,
                preferred_broll_pace="fast_cuts",
                subtitle_color_primary="#00F5FF",
                subtitle_font="Montserrat",
                total_revisions_learned=0,
                style_dna_summary="High-retention, direct curiosity hooks, minimal fluff, spoken colloquial cadence."
            )
            db.add(profile)
            db.commit()
            db.refresh(profile)
        else:
            # Backwards compatibility check for newly added columns
            changed = False
            if not getattr(profile, "custom_niche", None):
                profile.custom_niche = "Tech & AI Engineering"
                changed = True
            if not getattr(profile, "target_audience", None):
                profile.target_audience = "Creators, Developers & Tech Enthusiasts"
                changed = True
            if not getattr(profile, "tone_of_voice", None):
                profile.tone_of_voice = "Conversational, sharp, punchy with colloquial tech slang"
                changed = True
            if changed:
                db.commit()
                db.refresh(profile)
        return profile

    def update_creator_dna(
        self,
        db: Session,
        user_id: str,
        custom_niche: Optional[str] = None,
        target_audience: Optional[str] = None,
        tone_of_voice: Optional[str] = None,
        primary_language: Optional[str] = None,
        channel_handle: Optional[str] = None,
        signature_catchphrases: Optional[List[str]] = None,
        forbidden_words: Optional[List[str]] = None,
        silence_threshold_sec: Optional[float] = None,
        preferred_broll_pace: Optional[str] = None,
        subtitle_font: Optional[str] = None,
        subtitle_color: Optional[str] = None
    ) -> CreatorProfile:
        """Update creator's custom genre, voice, constraints, and editing preferences."""
        profile = self.get_or_create_profile(db, user_id)
        if custom_niche is not None:
            profile.custom_niche = custom_niche.strip()
        if target_audience is not None:
            profile.target_audience = target_audience.strip()
        if tone_of_voice is not None:
            profile.tone_of_voice = tone_of_voice.strip()
        if primary_language is not None:
            profile.primary_language = primary_language.strip()
        if channel_handle is not None:
            profile.channel_handle = channel_handle.strip()
        if signature_catchphrases is not None:
            profile.signature_catchphrases = json.dumps(signature_catchphrases, ensure_ascii=False)
        if forbidden_words is not None:
            profile.forbidden_words = json.dumps(forbidden_words, ensure_ascii=False)
        if silence_threshold_sec is not None:
            profile.silence_threshold_sec = round(silence_threshold_sec, 3)
        if preferred_broll_pace is not None:
            profile.preferred_broll_pace = preferred_broll_pace
        if subtitle_font is not None:
            profile.subtitle_font = subtitle_font
        if subtitle_color is not None:
            profile.subtitle_color_primary = subtitle_color

        profile.updated_at = datetime.datetime.now(datetime.timezone.utc)
        db.commit()
        db.refresh(profile)
        return profile

    def learn_from_edit(
        self,
        db: Session,
        user_id: str,
        original_text: str,
        edited_text: str
    ) -> Dict[str, Any]:
        """
        Hyper-tunes the creator's profile from an edit:
        1. Adds stripped words/sentences to forbidden list.
        2. Adds newly introduced phrases to signature vocabulary.
        3. Recalculates average hook length.
        """
        profile = self.get_or_create_profile(db, user_id)

        orig_phrases = [p.strip() for p in re.split(r"[.\n!?]", original_text) if len(p.strip()) > 8]
        edit_phrases = [p.strip() for p in re.split(r"[.\n!?]", edited_text) if len(p.strip()) > 8]

        # Extract deleted phrases
        deleted = [p for p in orig_phrases if p not in edited_text and len(p.split()) >= 3]

        # Extract added phrases
        added = [p for p in edit_phrases if p not in original_text and len(p.split()) >= 3]

        # Update forbidden phrases
        current_forbidden = set(json.loads(profile.forbidden_words or "[]"))
        for d in deleted[:3]:
            # Clean off markdown
            clean_d = re.sub(r"[#*\[\]]", "", d).strip()
            if clean_d and len(clean_d) < 80:
                current_forbidden.add(clean_d)
        profile.forbidden_words = json.dumps(list(current_forbidden)[:30], ensure_ascii=False)

        # Update signature catchphrases
        current_signatures = set(json.loads(profile.signature_catchphrases or "[]"))
        for a in added[:3]:
            clean_a = re.sub(r"[#*\[\]]", "", a).strip()
            if clean_a and len(clean_a) < 60:
                current_signatures.add(clean_a)
        profile.signature_catchphrases = json.dumps(list(current_signatures)[:30], ensure_ascii=False)

        # Recalculate target hook word count
        first_line = [line.strip() for line in re.sub(r"[#*\[\]]", "", edited_text).splitlines() if line.strip()]
        if first_line:
            new_hook_len = len(first_line[0].split())
            if 4 <= new_hook_len <= 30:
                # Running exponential average
                profile.avg_hook_words = int(round((profile.avg_hook_words * 0.7) + (new_hook_len * 0.3)))

        profile.total_revisions_learned += 1
        profile.updated_at = datetime.datetime.now(datetime.timezone.utc)

        # Update style summary
        profile.style_dna_summary = (
            f"Tuned over {profile.total_revisions_learned} revisions. "
            f"Avg hook: {profile.avg_hook_words} words. "
            f"Active signatures: {len(current_signatures)}. "
            f"Strict forbidden rules: {len(current_forbidden)}."
        )

        db.commit()
        db.refresh(profile)

        return {
            "user_id": user_id,
            "total_revisions_learned": profile.total_revisions_learned,
            "learned_forbidden_added": len(deleted),
            "learned_signatures_added": len(added),
            "current_avg_hook_words": profile.avg_hook_words,
            "summary": profile.style_dna_summary
        }

    def clone_from_past_transcripts(
        self,
        db: Session,
        user_id: str,
        transcripts: List[str]
    ) -> Dict[str, Any]:
        """
        Instant 'To-a-T' Style Cloning: Analyzes multiple past scripts or video transcripts
        to immediately construct the creator's voice signature.
        """
        profile = self.get_or_create_profile(db, user_id)
        if not transcripts:
            return {"status": "no_data"}

        all_words = []
        openings = []
        hook_lengths = []

        for text in transcripts:
            # Save sample to DB
            sample = CreatorVoiceSample(
                user_id=user_id,
                sample_text=text[:3000],
                source_type="past_transcript"
            )
            db.add(sample)

            clean = re.sub(r"[#*\[\]]", "", text).strip()
            lines = [line.strip() for line in clean.splitlines() if line.strip()]
            if lines:
                openings.append(lines[0])
                hook_lengths.append(len(lines[0].split()))

            words = clean.lower().split()
            all_words.extend(words)

        # Detect repeated 2-word and 3-word n-grams as signature catchphrases
        ngrams = []
        for i in range(len(all_words) - 2):
            w1, w2, w3 = all_words[i], all_words[i+1], all_words[i+2]
            if len(w1) > 2 and len(w2) > 2 and len(w3) > 2:
                ngrams.append(f"{w1} {w2} {w3}")

        ngram_counts = Counter(ngrams)
        common_catchphrases = [phrase for phrase, cnt in ngram_counts.most_common(8) if cnt >= 2]

        current_signatures = set(json.loads(profile.signature_catchphrases or "[]"))
        current_signatures.update(common_catchphrases)
        for op in openings[:4]:
            if len(op.split()) <= 15:
                current_signatures.add(op)

        profile.signature_catchphrases = json.dumps(list(current_signatures)[:35], ensure_ascii=False)
        if hook_lengths:
            profile.avg_hook_words = int(round(sum(hook_lengths) / len(hook_lengths)))

        profile.updated_at = datetime.datetime.now(datetime.timezone.utc)
        profile.style_dna_summary = (
            f"Cloned from {len(transcripts)} past transcripts. "
            f"Target hook: {profile.avg_hook_words} words. "
            f"Identified {len(current_signatures)} signature patterns."
        )

        db.commit()
        db.refresh(profile)

        return {
            "status": "style_cloned",
            "samples_analyzed": len(transcripts),
            "avg_hook_words": profile.avg_hook_words,
            "signature_phrases_count": len(current_signatures),
            "signatures_sample": list(current_signatures)[:5],
            "style_dna_summary": profile.style_dna_summary
        }

    def update_edit_preferences(
        self,
        db: Session,
        user_id: str,
        silence_threshold_sec: Optional[float] = None,
        preferred_broll_pace: Optional[str] = None,
        subtitle_color: Optional[str] = None,
        subtitle_font: Optional[str] = None
    ) -> CreatorProfile:
        """Update creator's personalized video editing rhythm and visual style."""
        profile = self.get_or_create_profile(db, user_id)
        if silence_threshold_sec is not None:
            profile.silence_threshold_sec = round(silence_threshold_sec, 3)
        if preferred_broll_pace is not None:
            profile.preferred_broll_pace = preferred_broll_pace
        if subtitle_color is not None:
            profile.subtitle_color_primary = subtitle_color
        if subtitle_font is not None:
            profile.subtitle_font = subtitle_font

        profile.updated_at = datetime.datetime.now(datetime.timezone.utc)
        db.commit()
        db.refresh(profile)
        return profile
