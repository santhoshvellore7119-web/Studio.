import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
from studio.config import settings
from studio.edit_engine.multilingual_nlp import normalize_unicode


def _resolve_unicode_font(size: int = 34) -> ImageFont.FreeTypeFont:
    """Resolve a system font supporting Latin, Tamil, Devanagari, Arabic, and CJK cleanly."""
    candidates = [
        r"C:\Windows\Fonts\Nirmala.ttf",     # Windows comprehensive Indic + Latin
        r"C:\Windows\Fonts\NirmalaB.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_callout_card_png(
    out_png: str,
    title_text: str,
    subtitle_text: str = "VERIFIED INSIGHT",
    accent_hex: str = "#00F5FF",
    width: int = 560,
    height: int = 126
) -> str:
    """Render a crisp RGBA glassmorphic lower-third / callout overlay PNG supporting any Unicode language."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Parse accent color
    hx = accent_hex.lstrip("#")
    try:
        ac = tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    except Exception:
        ac = (0, 245, 255, 255)

    # Dark rounded panel with subtle accent border
    draw.rounded_rectangle([(0, 0), (width - 1, height - 1)], radius=18, fill=(14, 18, 28, 218), outline=ac, width=3)
    # Left glowing vertical accent bar
    draw.rounded_rectangle([(12, 16), (22, height - 16)], radius=4, fill=ac)

    font_sub = _resolve_unicode_font(20)
    font_main = _resolve_unicode_font(32)

    sub_clean = normalize_unicode(subtitle_text)[:42]
    main_clean = normalize_unicode(title_text)[:34]

    draw.text((38, 18), sub_clean, font=font_sub, fill=ac)
    draw.text((38, 52), main_clean, font=font_main, fill=(248, 250, 252, 255))

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG")
    return out_png


def render_intro_banner_png(
    out_png: str,
    headline: str,
    subtitle: str,
    accent_hex: str = "#00F5FF",
    width: int = 1280,
    height: int = 220
) -> str:
    """Render a sleek centered kinetic title banner PNG for the cold-open / intro hook."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    hx = accent_hex.lstrip("#")
    try:
        ac = tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    except Exception:
        ac = (0, 245, 255, 255)

    draw.rounded_rectangle([(20, 12), (width - 20, height - 12)], radius=24, fill=(10, 14, 24, 210), outline=ac, width=4)
    font_h = _resolve_unicode_font(48)
    font_s = _resolve_unicode_font(28)

    h_clean = normalize_unicode(headline)[:38]
    s_clean = normalize_unicode(subtitle)[:58]

    draw.text((64, 46), h_clean, font=font_h, fill=(255, 255, 255, 255))
    draw.text((64, 122), s_clean, font=font_s, fill=ac)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG")
    return out_png


class HumanCraftRenderer:
    """Experienced Human-Grade Video Master Renderer.
    Executes multi-stage broadcast craft via FFmpeg:
    1. Cold-open teaser extraction (when selected by RL policy)
    2. Segment-accurate cutting with 25ms audio de-click fades & J-cut bridges
    3. Dynamic RL-driven camera punch-in zooms (1.13x) + broadcast contrast/saturation polish
    4. Unicode RGBA PNG intro cards, callout overlays, and picture-in-picture cards
    5. Physical SFX mixing (whoosh, pop, ding, snap) at exact timeline timestamps
    6. Optional subtle warm ambient music bed auto-ducked beneath speech
    7. Final EBU R128 -14.0 LUFS YouTube mastering (+faststart H.264/AAC)
    """

    def __init__(self, ffmpeg_bin: Optional[str] = None):
        self.ffmpeg_bin = ffmpeg_bin or settings.ffmpeg_path
        self.sfx_dir = settings.data_dir / "sfx"

    def render_human_master(
        self,
        input_path: str,
        timeline_decisions: List[Dict[str, Any]],
        output_path: str,
        work_dir: Path,
        target_res: Tuple[int, int] = (1920, 1080),
        enable_color_polish: bool = True,
        enable_music_bed: bool = True,
        intro_headline: str = "KEY BREAKDOWN",
        intro_subtitle: str = "Real-World Test & Analysis",
        accent_hex: str = "#00F5FF",
        visual_effects: Optional[List[Dict[str, Any]]] = None,
        subtitles_ass_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Render complete broadcast-ready MP4 combining RL actions, visual polish, overlays, and SFX mixing."""
        work_dir.mkdir(parents=True, exist_ok=True)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        kept = [d for d in timeline_decisions if d.get("action_id", 1) != 0]
        if not kept:
            kept = timeline_decisions[:max(1, len(timeline_decisions) // 2)]

        # Cap trim filtergraph complexity at 32 segments for speed & FFmpeg command-line stability
        if len(kept) > 32:
            # Merge closely spaced kept segments while keeping punch-in metadata
            merged = []
            for d in kept:
                if merged and (d["start"] - merged[-1]["end"]) <= 0.20 and len(merged) >= 24:
                    merged[-1]["end"] = d["end"]
                    merged[-1]["duration"] = round(merged[-1]["end"] - merged[-1]["start"], 3)
                else:
                    merged.append(dict(d))
            kept = merged[:32]

        # Reorder Cold-Open Teaser hook to start if RL selected KEEP_TEASER_ANCHOR beyond index 1
        teaser_clips = [d for i, d in enumerate(kept) if d.get("action_id") == 5 and i >= 2]
        teaser_used = False
        ordered_clips: List[Dict[str, Any]] = []
        if teaser_clips:
            t_seg = dict(teaser_clips[0])
            # Take up to 4.0s teaser bite
            t_seg["end"] = min(t_seg["end"], t_seg["start"] + 4.0)
            t_seg["duration"] = round(max(0.8, t_seg["end"] - t_seg["start"]), 3)
            t_seg["is_teaser"] = True
            ordered_clips.append(t_seg)
            teaser_used = True
        ordered_clips.extend(kept)

        W, H = target_res
        color_eq = ",eq=contrast=1.04:saturation=1.06:gamma=1.01" if enable_color_polish else ""

        v_filters = []
        a_filters = []
        concat_tags = []
        running_t = 0.0
        sfx_events: List[Tuple[float, str]] = []
        overlay_cards: List[Tuple[float, float, str, str]] = []

        if teaser_used:
            sfx_events.append((max(0.1, ordered_clips[0]["duration"] - 0.15), "whoosh"))

        for i, seg in enumerate(ordered_clips):
            s = float(seg["start"])
            e = float(seg["end"])
            dur = max(0.25, e - s)
            act_id = int(seg.get("action_id", 1))

            # Action 3: dynamic 1.13x centered zoom punch-in
            if act_id == 3 and not seg.get("is_teaser"):
                vf = (
                    f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,"
                    f"crop=w=iw*0.885:h=ih*0.885,scale={W}:{H}:force_original_aspect_ratio=decrease,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1{color_eq}[v{i}];"
                )
            else:
                vf = (
                    f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,"
                    f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1{color_eq}[v{i}];"
                )
            v_filters.append(vf)

            # Audio segment with smooth 25ms de-click fades (J-cut feel across boundaries)
            fade_d = min(0.03, dur * 0.12)
            fade_out_st = max(0.0, dur - fade_d)
            af = (
                f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[a{i}];"
            )
            a_filters.append(af)
            concat_tags.append(f"[v{i}][a{i}]")

            # Action 4: RL-selected B-roll / Graphic Callout card + Pop/Ding SFX
            if act_id == 4 and len(overlay_cards) < 4 and seg.get("text"):
                card_png = str(work_dir / f"rl_card_{i}.png")
                words_list = seg["text"].strip().split()
                headline = " ".join(words_list[:4]).upper()
                render_callout_card_png(card_png, headline, "KEY INSIGHT", accent_hex=accent_hex)
                overlay_cards.append((running_t + 0.15, min(running_t + min(3.2, dur), running_t + 3.2), card_png, "top_right"))
                sfx_events.append((running_t + 0.15, "pop"))

            running_t += dur

        total_out_dur = max(1.0, running_t)

        # Add Intro Title Banner card near start (after teaser if teaser exists)
        intro_start = ordered_clips[0]["duration"] if teaser_used else 0.25
        if total_out_dur > 4.0 and intro_headline:
            intro_png = str(work_dir / "intro_banner.png")
            render_intro_banner_png(intro_png, intro_headline, intro_subtitle, accent_hex=accent_hex)
            overlay_cards.insert(0, (intro_start, min(total_out_dur - 0.3, intro_start + 3.0), intro_png, "lower_center"))
            sfx_events.append((intro_start, "whoosh"))

        # Add user-requested visual_effects mapped onto output timestamps
        if visual_effects:
            for j, fx in enumerate(visual_effects[:4]):
                ts = min(max(0.2, float(fx.get("timestamp_sec", 2.0))), max(0.5, total_out_dur - 1.5))
                fx_dur = min(3.2, float(fx.get("duration_sec", 3.0)))
                img_p = fx.get("image_path")
                if not img_p or not os.path.exists(img_p):
                    img_p = str(work_dir / f"user_fx_{j}.png")
                    lbl = fx.get("text_content") or fx.get("trigger_keyword_or_topic") or "HIGHLIGHT"
                    render_callout_card_png(img_p, lbl, "CREATOR CALLOUT", accent_hex=accent_hex)
                overlay_cards.append((ts, min(total_out_dur - 0.1, ts + fx_dur), img_p, fx.get("position", "top_right")))
                if fx.get("sound_effect") and fx["sound_effect"] != "none":
                    sfx_events.append((ts, fx["sound_effect"]))

        # Build FFmpeg inputs and filtergraph
        inputs = ["-i", str(input_path)]
        input_idx = 1

        concat_str = "".join(concat_tags) + f"concat=n={len(ordered_clips)}:v=1:a=1[v_cat][a_voice];"
        curr_v = "v_cat"
        overlay_filter = ""

        for k, (t0, t1, png_path, pos) in enumerate(overlay_cards[:5]):
            inputs.extend(["-loop", "1", "-t", f"{t1 - t0 + 0.5:.2f}", "-i", png_path])
            if pos == "lower_center":
                xy = "x=(W-w)/2:y=H-h-70"
            elif pos == "lower_third":
                xy = "x=60:y=H-h-80"
            else:
                xy = "x=W-w-50:y=50"
            next_v = f"v_ov_{k}"
            # Shift overlay stream PTS to start at t0 cleanly
            overlay_filter += f"[{input_idx}:v]setpts=PTS-STARTPTS+{t0:.2f}/TB,format=rgba[ov_src_{k}];"
            overlay_filter += f"[{curr_v}][ov_src_{k}]overlay={xy}:eof_action=pass:enable='between(t,{t0:.2f},{t1:.2f})'[{next_v}];"
            curr_v = next_v
            input_idx += 1

        # Mix real physical SFX + subtle warm ambient pad if enabled
        audio_mix_streams = ["[a_voice_main]"]
        audio_prep = "[a_voice]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[a_voice_main];"

        if enable_music_bed:
            # Subtle warm chord pad lowpassed & ducked via volume -26dB
            audio_prep += (
                f"aevalsrc=0.015*(sin(2*PI*130.81*t)+0.7*sin(2*PI*196.00*t)+0.5*sin(2*PI*246.94*t)):d={total_out_dur:.2f}:s=44100,"
                f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,lowpass=f=550,volume=0.22[a_bed];"
            )
            audio_mix_streams.append("[a_bed]")

        sfx_rendered_count = 0
        for m, (st_t, sfx_name) in enumerate(sfx_events[:6]):
            wav_p = self.sfx_dir / f"{sfx_name}.wav"
            if wav_p.exists():
                inputs.extend(["-i", str(wav_p)])
                ms = max(0, int(st_t * 1000))
                tag = f"a_sfx_{m}"
                audio_prep += (
                    f"[{input_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    f"volume=0.38,adelay={ms}|{ms}[{tag}];"
                )
                audio_mix_streams.append(f"[{tag}]")
                input_idx += 1
                sfx_rendered_count += 1

        if len(audio_mix_streams) > 1:
            mix_str = "".join(audio_mix_streams) + f"amix=inputs={len(audio_mix_streams)}:duration=first:dropout_transition=0.5:normalize=0,"
        else:
            mix_str = "[a_voice_main]"

        a_final = mix_str + f"loudnorm=I={settings.target_lufs}:LRA=11:TP=-1.5[a_out]"
        full_filter = "".join(v_filters) + "".join(a_filters) + concat_str + overlay_filter + audio_prep + a_final

        cmd = [
            self.ffmpeg_bin,
            "-y",
        ] + inputs + [
            "-filter_complex", full_filter,
            "-map", f"[{curr_v}]",
            "-map", "[a_out]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "21",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_path),
        ]

        fallback_used = False
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except Exception:
            fallback_used = True
            from studio.edit_engine.video_renderer import PhysicalVideoRenderer
            keeps_simple = [(float(d["start"]), float(d["end"])) for d in kept]
            PhysicalVideoRenderer(self.ffmpeg_bin).render_final_video(
                input_media_path=input_path,
                keep_intervals=keeps_simple,
                output_mp4_path=str(output_path),
                target_lufs=settings.target_lufs,
                multicam_zoom=True
            )

        return {
            "status": "rendered",
            "output_file": str(output_path),
            "teaser_hook_prepended": teaser_used,
            "overlays_rendered": len(overlay_cards[:5]),
            "sfx_rendered": sfx_rendered_count,
            "music_bed_enabled": enable_music_bed and not fallback_used,
            "fallback_renderer_used": fallback_used,
            "final_estimated_duration_sec": round(total_out_dur, 2),
        }
