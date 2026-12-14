import io
import streamlit as st
from pydub import AudioSegment
from dotenv import dotenv_values
from openai import OpenAI

env = dotenv_values(".env")

AUDIO_TRANSCRIBE_MODEL = "whisper-1"

# Ceny w USD za 1M tokenów
PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}
WHISPER_PRICE_PER_MIN = 0.006


def init_usage():
    if "usage" not in st.session_state:
        st.session_state.usage = {
            "tokens_in": 0,
            "tokens_out": 0,
            "audio_sec": 0.0,
            "cost": {"Transkrypcja": 0.0, "Tłumaczenie": 0.0, "Filtr rodzinny": 0.0},
            "log": [],
        }


def reset_usage():
    st.session_state.pop("usage", None)
    init_usage()


def add_llm_cost(category: str, model: str, usage):
    p = PRICING[model]
    cost = (usage.prompt_tokens * p["input"] + usage.completion_tokens * p["output"]) / 1_000_000
    u = st.session_state.usage
    u["tokens_in"] += usage.prompt_tokens
    u["tokens_out"] += usage.completion_tokens
    u["cost"][category] += cost
    u["log"].append({
        "Operacja": category,
        "Model": model,
        "Tokeny (we/wy)": f"{usage.prompt_tokens}/{usage.completion_tokens}",
        "Koszt ($)": round(cost, 6),
    })


def add_whisper_cost(seconds: float):
    cost = seconds / 60 * WHISPER_PRICE_PER_MIN
    u = st.session_state.usage
    u["audio_sec"] += seconds
    u["cost"]["Transkrypcja"] += cost
    u["log"].append({
        "Operacja": "Transkrypcja",
        "Model": AUDIO_TRANSCRIBE_MODEL,
        "Tokeny (we/wy)": f"{seconds:.0f} s audio",
        "Koszt ($)": round(cost, 6),
    })


def render_costs(box):
    u = st.session_state.usage
    total = sum(u["cost"].values())
    with box:
        st.subheader("💰 Koszt (sesja)")
        st.metric("Łącznie", f"${total:.4f}")
        for category, value in u["cost"].items():
            st.write(f"{category}: **${value:.4f}**")
        st.caption(
            f"Tokeny: {u['tokens_in']} wejście / {u['tokens_out']} wyjście · "
            f"Audio: {u['audio_sec'] / 60:.1f} min"
        )
        if u["log"]:
            with st.expander("Ostatnie operacje"):
                st.dataframe(list(reversed(u["log"]))[:10], hide_index=True)
        st.button("Zeruj koszty", on_click=reset_usage)
        st.caption("Wartości są szacunkowe. Rzeczywiste rozliczenie jest w panelu OpenAI.")

        
#@st.cache_resource
#def get_openai_client():
    #return OpenAI(api_key=env["OPENAI_API_KEY"])

@st.cache_resource
def get_openai_client(api_key: str):
    return OpenAI(api_key=api_key)

def transcribe_audio(audio_bytes):
    openai_client = get_openai_client(st.session_state["openai_api_key"])
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "audio.mp3"
    transcript = openai_client.audio.transcriptions.create(
        file=audio_file,
        model=AUDIO_TRANSCRIBE_MODEL,
        response_format="verbose_json",
    )
    segments = []
    for seg in getattr(transcript, "segments", None) or []:
        get = (lambda k: seg[k]) if isinstance(seg, dict) else (lambda k: getattr(seg, k))
        segments.append({
            "start": float(get("start")),
            "end": float(get("end")),
            "text": get("text").strip().replace("\n", " "),
        })
    # Koszt Whispera liczony od długości nagrania
    duration = getattr(transcript, "duration", None) or (segments[-1]["end"] if segments else 0)
    add_whisper_cost(float(duration))

    # Jedna linia = jeden segment (potrzebne do dopasowania czasów w SRT)
    text = "\n".join(s["text"] for s in segments) if segments else transcript.text
    return text, getattr(transcript, "language", None), segments

def chat(system_prompt: str, text: str, category: str) -> str:
    """Wywołanie wybranego modelu z zapisem kosztu."""
    openai_client = get_openai_client(st.session_state["openai_api_key"])
    model = st.session_state["llm_model"]
    response = openai_client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
    )
    add_llm_cost(category, model, response.usage)
    return response.choices[0].message.content

def translate_to_pl(text: str, category: str = "Tłumaczenie") -> str:
    return chat("Jesteś tłumaczem. Przetłumacz tekst na język polski. "
                "Zachowaj dokładnie tę samą liczbę linii co w oryginale: każda linia oryginału "
                "ma mieć jedną odpowiadającą linię tłumaczenia. Nie łącz i nie dziel linii. "
                "Zachowaj numerację i znaczniki czasu, jeśli występują. ",
                text,
                category,
    )


def format_srt_time(seconds: float) -> str:
    ms_total = int(round(seconds * 1000))
    h, ms_total = divmod(ms_total, 3_600_000)
    m, ms_total = divmod(ms_total, 60_000)
    s, ms = divmod(ms_total, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def build_srt(text: str, segments: list) -> tuple[str, bool]:
    """Zwraca (treść SRT, czy czasy dopasowano dokładnie 1:1 do segmentów)."""
    if not segments or not text.strip():
        return "", True

    lines = text.split("\n")
    exact = len(lines) == len(segments)

    if exact:
        timings = [(s["start"], s["end"]) for s in segments]
    else:
        # Fallback: rozkładamy linie proporcjonalnie do długości na całym czasie nagrania
        lines = [l for l in lines if l.strip()]
        if not lines:
            return "", False
        start_total = segments[0]["start"]
        total = max(segments[-1]["end"] - start_total, 0.001)
        weights = [max(len(l), 1) for l in lines]
        weight_sum = sum(weights)
        timings, cursor = [], start_total
        for w in weights:
            duration = total * w / weight_sum
            timings.append((cursor, cursor + duration))
            cursor += duration

    entries, idx = [], 1
    for line, (start, end) in zip(lines, timings):
        if not line.strip():
            continue  # pusta linia (np. po usunięciu wulgaryzmów) = brak napisu
        entries.append(
            f"{idx}\n{format_srt_time(start)} --> {format_srt_time(end)}\n{line.strip()}\n"
        )
        idx += 1

    return "\n".join(entries), exact


def family_filter(text: str, mode: str, translate_to_polish: bool = False) -> str:
    openai_client = get_openai_client(st.session_state["openai_api_key"])

    # Krok 1: dosłowne tłumaczenie (jeśli wybrano wersję polską)
    if translate_to_polish:
        text = translate_to_pl(text, category="Filtr rodzinny")

    # Krok 2: filtr zmieniający tylko niecenzuralne fragmenty
    if mode == "Usuń":
        instruction = (
            "Usuń z tekstu niecenzuralne, wulgarne i nieprzyzwoite słowa oraz fragmenty."
        )
    else:
        instruction = (
            "Zamień niecenzuralne, wulgarne i nieprzyzwoite słowa oraz fragmenty "
            "na łagodniejsze, neutralne odpowiedniki."
        )

    return chat(
        "Jesteś filtrem treści rodzinnych. "
        f"{instruction} "
        "Pozostałą część tekstu zostaw bez zmian, w tym samym języku, "
        "z zachowaniem układu, numeracji i znaczników czasu (jeśli występują). "
        "Zwróć wyłącznie przefiltrowany tekst, bez komentarzy."
        "Zachowaj dokładnie tę samą liczbę linii. Jeśli cała linia zostanie usunięta, "
        "zostaw w jej miejscu pustą linię. ",
        text,
        "Filtr rodzinny",
    )

def save_buttons(text: str, base_name: str, label: str):
    """Wybór formatu (txt / srt) i jeden przycisk zapisu."""
    fmt = st.radio(
        "Format zapisu",
        ["txt", "srt"],
        horizontal=True,
        key=f"fmt_{base_name}",
        help="txt: zwykły tekst. srt: napisy z czasami, do wyświetlania razem z wideo "
             "(np. w VLC). Plik .srt nazwij tak samo jak film.",
    )

    if fmt == "srt":
        segments = st.session_state.get("audio_segments") or []
        data, exact = build_srt(text, segments)
        mime = "application/x-subrip"
        disabled = not data
    else:
        data, exact = text, True
        mime = "text/plain"
        disabled = False

    st.download_button(
        f"Zapisz {label} (.{fmt})",
        data=data,
        file_name=f"{base_name}.{fmt}",
        mime=mime,
        key=f"dl_{base_name}",
        disabled=disabled,
        use_container_width=False,
    )

    if fmt == "srt":
        if not st.session_state.get("audio_segments"):
            st.caption("Brak znaczników czasu. Wykonaj ponownie „Transkrybuj audio”.")
        elif not exact:
            st.caption(
                "⚠️ Liczba linii różni się od liczby segmentów nagrania, "
                "więc czasy napisów rozłożono proporcjonalnie."
            )

#
# MAIN
#
st.set_page_config(layout="wide")
st.title("Generator napisów do filmów i teledysków")

init_usage()

# OpenAI API key protection
if not st.session_state.get("openai_api_key"):
    if "OPENAI_API_KEY" in env:
        st.session_state["openai_api_key"] = env["OPENAI_API_KEY"]

    else:
        st.info("Dodaj swój klucz API OpenAI aby móc korzystać z tej aplikacji")
        st.session_state["openai_api_key"] = st.text_input("Klucz API", type="password")
        if st.session_state["openai_api_key"]:
            st.rerun()

if not st.session_state.get("openai_api_key"):
    st.stop()

with st.sidebar:
    st.header("⚙️ Ustawienia")
    st.radio(
        "Model (tłumaczenie i filtr rodzinny)",
        list(PRICING.keys()),
        key="llm_model",
        help="gpt-4o: dokładniejszy, droższy. gpt-4o-mini: tańszy, "
             "wystarczający do większości napisów. Transkrypcja zawsze używa whisper-1.",
    )
    p = PRICING[st.session_state["llm_model"]]
    st.caption(f"Cena: ${p['input']:.2f} / ${p['output']:.2f} za 1M tokenów (wejście / wyjście)")
    st.divider()
    cost_box = st.container()  # wypełniany na końcu skryptu

# Inicjalizacja stanów
if "show_video" not in st.session_state:
    st.session_state.show_video = False
if "audio_mp3" not in st.session_state:
    st.session_state.audio_mp3 = None
if "audio_text" not in st.session_state:
    st.session_state.audio_text = None
if "translated_text" not in st.session_state:
    st.session_state.translated_text = None
if "audio_lang" not in st.session_state:
    st.session_state.audio_lang = None
if "filtered_text" not in st.session_state:
    st.session_state.filtered_text = None
if "audio_segments" not in st.session_state:
    st.session_state.audio_segments = None

uploaded_file = st.file_uploader("Wybierz plik wideo")

if not uploaded_file:
    st.info("Wgraj plik")
    st.session_state.show_video = False
    st.session_state.audio_mp3 = None
    st.session_state.audio_text = None
    st.session_state.translated_text = None
    st.session_state.audio_lang = None
    st.session_state.filtered_text = None
    st.session_state.pop("edit_original", None)
    st.session_state.pop("edit_translated", None)
    st.session_state.pop("edit_filtered", None)
    st.session_state.audio_segments = None
else:
    date = uploaded_file.getvalue()

    col1, col2, col3, _ = st.columns([1, 1, 1, 7])
    if col1.button("Włącz wideo"):
        st.session_state.show_video = True
    if col2.button("Wyłącz wideo"):
        st.session_state.show_video = False
    if col3.button("Wyodrębnij dźwięk"):
        st.session_state.audio_text = None
        st.session_state.translated_text = None
        with st.spinner("Wyodrębnianie dźwięku..."):
            try:
                audio = AudioSegment.from_file(io.BytesIO(date))
                buffer = io.BytesIO()
                audio.export(buffer, format="mp3")
                st.session_state.audio_mp3 = buffer.getvalue()
            except Exception as e:
                st.session_state.audio_mp3 = None
                st.error(f"Nie udało się wyodrębnić dźwięku: {e}")

    if st.session_state.show_video:
        st.video(date)

    if st.session_state.audio_mp3:
        st.audio(st.session_state.audio_mp3, format="audio/mp3")
        st.download_button(
            "Pobierz dźwięk (MP3)",
            data=st.session_state.audio_mp3,
            file_name="dzwiek_z_wideo.mp3",
            mime="audio/mp3",
        )
        if st.button("Transkrybuj audio"):
            with st.spinner("Transkrypcja..."):
                try:
                    text, lang, segments= transcribe_audio(st.session_state.audio_mp3)
                    st.session_state.audio_text = text
                    st.session_state.audio_lang = lang
                    st.session_state.audio_segments = segments
                    st.session_state.translated_text = None
                    st.session_state.filtered_text = None
                    st.session_state.edit_original = text
                    st.session_state.pop("edit_translated", None)
                    st.session_state.pop("edit_filtered", None)
                    st.session_state.pop("filtered_source", None)
                except Exception as e:
                    st.session_state.audio_text = None
                    st.session_state.audio_lang = None
                    st.session_state.audio_segments = None
                    st.error(f"Błąd transkrypcji: {e}")

    if st.session_state.audio_text:
        st.subheader("Transkrypcja")

        is_polish = (st.session_state.audio_lang or "").lower() in ("polish", "pl")
        if st.session_state.audio_lang:
            st.caption(f"Wykryty język: {st.session_state.audio_lang}")

        # Aktualna (ewentualnie poprawiona przez użytkownika) wersja tekstu
        original_text = st.session_state.get("edit_original", st.session_state.audio_text)
        translated_text = st.session_state.get(
            "edit_translated", st.session_state.translated_text
        )
        filtered_text = st.session_state.get(
        "edit_filtered", st.session_state.filtered_text
        )
        
        edit_help = ("Po edycji kliknij poza pole lub naciśnij Ctrl+Enter, "
                    "dopiero potem zapisz plik.")


        ctrl_left, _, _ = st.columns(3)
        with ctrl_left:
            filter_mode = st.radio(
                "Tryb filtra rodzinnego",
                ["Zamień", "Usuń"],
                horizontal=True,
                help="Zamień: wulgaryzmy zostaną zastąpione łagodniejszymi słowami. "
                     "Usuń: wulgarne fragmenty zostaną wycięte.",
            )
            filter_source = st.radio(
                "Filtruj tekst na:",
                ["oryginalny", "polski"],
                horizontal=True,
                help="oryginalny: wynik w języku oryginału, bez tłumaczenia. "
                     "polski: wynik jest przetłumaczony na polski i ocenzurowany.",
            )
            act1, act2 = st.columns(2)

            if act1.button("Przetłumacz na PL", disabled=is_polish, use_container_width=False):
                with st.spinner("Tłumaczenie..."):
                    try:
                        result = translate_to_pl(original_text)
                        st.session_state.translated_text = result
                        st.session_state.edit_translated = result
                        translated_text = result
                    except Exception as e:
                        st.session_state.translated_text = None
                        st.session_state.pop("edit_translated", None)
                        translated_text = None
                        st.error(f"Błąd tłumaczenia: {e}")

            if act2.button("Filtr rodzinny", use_container_width=False):
                # Tłumaczymy tylko wtedy, gdy wybrano "Polski", a oryginał nie jest po polsku
                needs_translation = filter_source == "polski" and not is_polish
                with st.spinner("Filtrowanie treści..."):
                    try:
                        result = family_filter(original_text, 
                                               filter_mode,
                                               translate_to_polish=needs_translation,
                                               )
                        st.session_state.filtered_text = result
                        st.session_state.edit_filtered = result
                        st.session_state.filtered_source = filter_source
                        filtered_text = result
                    except Exception as e:
                        st.session_state.filtered_text = None
                        st.session_state.pop("edit_filtered", None)
                        filtered_text = None
                        st.error(f"Błąd filtrowania: {e}")

# --- Pola tekstowe z przyciskami zapisu pod spodem ---
        left, middle, right = st.columns(3)

        with left:
            edited_original = st.text_area(
                "Oryginał", key="edit_original", height=300, help=edit_help
            )
            save_buttons(edited_original, "napisy_z_wideo", "oryginał")

        with middle:
            if is_polish:
                st.info("Transkrypcja jest już po polsku, tłumaczenie nie jest potrzebne.")
            elif translated_text:
                edited_translated = st.text_area(
                    "Tłumaczenie (PL)", key="edit_translated", height=300, help=edit_help
                )
                save_buttons(edited_translated, "napisy_z_wideo_PL", "tłumaczenie")
            else:
                st.info("Kliknij przycisk „Przetłumacz na PL”, aby zobaczyć tłumaczenie.")

        with right:
            if filtered_text:
                source_label = st.session_state.get("filtered_source", "Oryginalny")
                edited_filtered = st.text_area(
                    f"Wersja rodzinna ({source_label.lower()})",
                    key="edit_filtered",
                    height=300,
                    help=edit_help,
                )
                save_buttons(edited_filtered, "napisy_z_wideo_rodzinne", "wersję rodzinną")
            else:
                st.info("Kliknij „Filtr rodzinny”, aby zobaczyć wersję bez wulgaryzmów.")

render_costs(cost_box)