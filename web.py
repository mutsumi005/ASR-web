import torch
import torchaudio
import gradio as gr
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import base64

# === 載入模型與處理器 ===
model = WhisperForConditionalGeneration.from_pretrained("./results/checkpoint-1056")
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model.eval()

# === UI 語言表 ===
ui_langs = {
    "中文": {
        "title": "泰雅語語音辨識",
        "upload": "請上傳音檔或使用範例",
        "output": "轉錄結果（泰雅語羅馬拼音）",
        "output_note": "泰雅語羅馬拼音是使用拉丁字母書寫泰雅語的方式",
        "transcribe": "語音辨識",
        "clear": "清除",
        "ui_lang_label": "介面語言",
        "select_example": "選擇範例音檔",
    },
    "English": {
        "title": "Atayal Language ASR (automatic speech recognition)",
        "upload": "Upload audio or use example",
        "output": "Transcription (Romanized Atayal)",
        "output_note": "Romanization of Atayal is the use of the Latin alphabet to transliterate Atayal.",
        "transcribe": "Recognize",
        "clear": "Clear",
        "ui_lang_label": "Interface Language",
        "select_example": "Select Example Audio",
    }
}

about_info = {
    "中文": {
        "developer": "**系統開發：李偉源 / 徐嘉連**",
        "email": "**電子郵件：alien@csie.fju.edu.tw**",
        "ack": """
### 致謝
特別感謝錦繡台灣語言協會（Formosa Languages Association）提供寶貴的泰雅語語音資料，使本系統得以順利開發。
"""
    },
    "English": {
        "developer": "**System Design: Wei-Yuan Li / Jia-Lien Hsu**",
        "email": "**Email: alien@csie.fju.edu.tw**",
        "ack": """
### Acknowledgment
Special thanks to the Formosa Languages Association for providing valuable Atayal speech data, which enabled the successful development of this system.
"""
    }
}

example_files = [
    "4000911.wav",
    "4000728.wav",
    "4000707.wav",
    "E-3.mp3",
    "E-4.mp3",
    "E-10.mp3",
]

def trim_before_dollar_and_remove_all(text):
    dollar_pos = text.find('$')
    if dollar_pos != -1:
        text = text[:dollar_pos]
    return text.replace('$', '').strip()

def split_audio(audio_path, max_length_sec=30, sample_rate=16000):
    waveform, sr = torchaudio.load(audio_path)
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)
        waveform = resampler(waveform)
    max_samples = max_length_sec * sample_rate
    return [waveform[:, i:i + max_samples] for i in range(0, waveform.shape[1], max_samples)]

def transcribe_trimmed(audio_file):
    TOKENS_PER_SECOND = 3.5
    audio_chunks = split_audio(audio_file)

    lang_code = "english"
    lang_token = "<|en|>"
    decoder_ids = processor.get_decoder_prompt_ids(language=lang_code, task="transcribe")

    full_pred = []

    for chunk in audio_chunks:
        duration_sec = chunk.shape[1] / 16000
        max_len = int(TOKENS_PER_SECOND * duration_sec) + 10

        inputs = processor(
            chunk.numpy(),
            sampling_rate=16000,
            return_tensors="pt",
            text=lang_token
        )

        input_features = inputs.input_features.to(model.device)

        with torch.no_grad():
            gen_ids = model.generate(
                input_features,
                do_sample=False,
                num_beams=5,
                max_length=max_len,
                repetition_penalty=1.2,
                early_stopping=True,
                temperature=0.1,
                forced_decoder_ids=decoder_ids
            )

        pred = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
        full_pred.append(pred)

    final_output = " ".join(full_pred).strip()
    return trim_before_dollar_and_remove_all(final_output)

def update_ui_labels(ui_lang):
    labels = ui_langs[ui_lang]
    about = about_info[ui_lang]

    lab_html = ""
    if ui_lang == "中文":
        lab_html = f'''
            <div style="display: flex; align-items: center; margin-top: 10px;">
                <a href="https://alienatfju.github.io/lab/" target="_blank" style="display:flex; align-items:center; text-decoration:none; color:inherit;">
                    <img src="data:image/png;base64,{img2_base64}" style="height:50px; margin-right:10px;">
                    <span style="font-size:16px; font-weight:bold;">
                        知識工程實驗室
                    </span>
                </a>
            </div>
        '''

    csie_logo_html_updated = f'''
        <div style="display: flex; align-items: center; margin-top:10px;">
            <a href="https://alienatfju.github.io/lab/" target="_blank" style="display: flex; align-items: center; text-decoration: none; color: inherit;">
                <img src="data:image/png;base64,{img1_base64}" style="width: 80px; margin-right: 10px;">
                <span style="font-size: 18px; font-weight: bold;">
                    {'知識工程實驗室 / ' if ui_lang == '中文' else ''}Knowledge Engineering Lab
                </span>
            </a>
        </div>
    '''

    return (
        gr.update(value=f'''
            <div style="display:flex; align-items:center;">
                <img src="data:image/png;base64,{img_asr_base64}" style="height:40px; margin-right:10px;">
                <span style="font-size:32px; font-weight:bold;">{labels['title']}</span>
            </div>
        '''),
        gr.update(label=labels["ui_lang_label"]),
        gr.update(label=labels["select_example"]),
        gr.update(label=labels["upload"]),
        gr.update(label=labels["output"]),
        gr.update(value=labels["output_note"]),
        gr.update(value=labels["transcribe"]),
        gr.update(value=labels["clear"]),
        gr.update(value=about["developer"]),
        gr.update(value=about["email"]),
        gr.update(value=csie_logo_html_updated),
        gr.update(value=lab_html),
        gr.update(value=about["ack"]),
    )

def load_example_audio(filepath):
    return filepath

# === 載入圖片 base64 ===
img_asr_base64 = ""
with open("asr.png", "rb") as f:
    img_asr_base64 = base64.b64encode(f.read()).decode()

img1_base64 = ""
with open("CSIE logo.png", "rb") as f:
    img1_base64 = base64.b64encode(f.read()).decode()

img2_base64 = ""
with open("輔大資工.png", "rb") as f:
    img2_base64 = base64.b64encode(f.read()).decode()

with gr.Blocks() as demo:
    ui_lang_choice = gr.Radio(["中文", "English"], value="中文", label="介面語言")

    title = gr.HTML(f'''
        <div style="display:flex; align-items:center;">
            <img src="data:image/png;base64,{img_asr_base64}" style="height:40px; margin-right:10px;">
            <span style="font-size:32px; font-weight:bold;">{ui_langs["中文"]["title"]}</span>
        </div>
    ''')

    example_selector = gr.Dropdown(
        choices=example_files,
        value=example_files[0],
        label=ui_langs["中文"]["select_example"],
    )
    audio_input = gr.Audio(type="filepath", label=ui_langs["中文"]["upload"])
    output_text = gr.Textbox(label=ui_langs["中文"]["output"])
    rom_note = gr.Markdown(ui_langs["中文"]["output_note"])

    transcribe_btn = gr.Button(ui_langs["中文"]["transcribe"])
    clear_btn = gr.Button(ui_langs["中文"]["clear"])

    developer_md = gr.Markdown(about_info["中文"]["developer"])
    email_md = gr.Markdown(about_info["中文"]["email"])
    lab_name_md = gr.HTML(value="")
    csie_logo_html = gr.HTML(f'''
        <div style="display: flex; align-items: center; margin-top:10px;">
            <a href="https://alienatfju.github.io/lab/" target="_blank" style="display: flex; align-items: center; text-decoration: none; color: inherit;">
                <img src="data:image/png;base64,{img1_base64}" style="width: 80px; margin-right: 10px;">
                <span style="font-size: 18px; font-weight: bold;">
                    知識工程實驗室 / Knowledge Engineering Lab
                </span>
            </a>
        </div>
    ''')
    ack_md = gr.Markdown(about_info["中文"]["ack"])
    fudan_logo_html = gr.HTML(f'''
        <a href="https://csie2.fju.edu.tw/" target="_blank" style="display:inline-block; margin-top:10px;">
            <img src="data:image/png;base64,{img2_base64}" style="width:300px;">
        </a>
    ''')

    with gr.Column():
        developer_md
        email_md
        lab_name_md
        csie_logo_html
        ack_md
        fudan_logo_html

    ui_lang_choice.change(
        fn=update_ui_labels,
        inputs=ui_lang_choice,
        outputs=[
            title, ui_lang_choice, example_selector, audio_input, output_text,
            rom_note, transcribe_btn, clear_btn,
            developer_md, email_md, csie_logo_html, lab_name_md, ack_md
        ]
    )

    example_selector.change(fn=load_example_audio, inputs=example_selector, outputs=audio_input)

    transcribe_btn.click(fn=transcribe_trimmed, inputs=audio_input, outputs=output_text)

    clear_btn.click(fn=lambda: "", inputs=[], outputs=output_text)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=True)
