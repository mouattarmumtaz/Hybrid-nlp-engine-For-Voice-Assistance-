import gradio as gr
from core import NLPBackend
import PyPDF2

# Initialize backend containing all features and APIs
backend = NLPBackend()

# Restore the breathtaking Gradio Enterprise CSS
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    neutral_hue="slate",
    spacing_size="lg",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Outfit"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="linear-gradient(145deg, #0f172a 0%, #1e1b4b 100%)",
    body_text_color="#f8fafc",
    block_background_fill="rgba(255, 255, 255, 0.05)",
    block_border_width="1px",
    block_border_color="rgba(255, 255, 255, 0.1)",
    block_shadow="0 8px 32px 0 rgba(0, 0, 0, 0.3)",
    input_background_fill="rgba(15, 23, 42, 0.6)",
    input_border_color="rgba(255, 255, 255, 0.1)",
    button_primary_background_fill="linear-gradient(90deg, #6366f1 0%, #a855f7 100%)",
    button_primary_border_color="transparent",
    button_primary_text_color="#ffffff",
    panel_background_fill="rgba(255, 255, 255, 0.03)",
)

custom_css = """
.gradio-container { backdrop-filter: blur(20px); }
.title-box { text-align: center; padding: 40px 20px; background: rgba(255, 255, 255, 0.03); border-radius: 24px; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5); margin-bottom: 40px !important; }
.title-text { font-size: 3.5rem !important; background: -webkit-linear-gradient(45deg, #38bdf8, #818cf8, #e879f9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800 !important; margin-bottom: 10px !important; letter-spacing: -1px; }
.subtitle { color: #94a3b8 !important; font-size: 1.3rem; font-weight: 300; }
.section-title { font-size: 1.8rem !important; color: #e2e8f0 !important; font-weight: 600 !important; margin-bottom: 20px !important; }
button.primary:hover { transform: translateY(-3px) scale(1.02); box-shadow: 0 15px 25px rgba(168, 85, 247, 0.4) !important; transition: all 0.3s ease; }
textarea, input { color: white !important; }
#lang-dropdown input { color: black !important; background-color: white !important; }
div[role="listbox"], .options { background-color: white !important; }
div[role="listbox"] *, .options * { color: black !important; }
"""

def process_pipeline(audio_file, text_input, target_lang):
    # 1. Voice Note Processing (STT)
    text = text_input.strip() if text_input else ""
    
    if audio_file:
        transcription = backend.transcribe(audio_file)
        if transcription.startswith("Audio Processing Error"):
            return transcription, "Error", "Error", "Error", None
        text = transcription.strip()
    
    if not text:
        msg = "Microphone recorded silence. Please speak louder!" if audio_file else "Please upload/record audio or type text."
        return msg, "N/A", "N/A", "N/A", None
    
    # 2. Emotion & Classical NLP Keywords
    emo = backend.analyze_emotion(text)
    keywords = backend.get_keywords(text)
    
    # 3. Translation API & Voice Note Generation (TTS)
    lang_code = {"French":"fr", "Urdu":"ur", "Spanish":"es", "Arabic":"ar"}[target_lang]
    trans = backend.translate(text, lang_code)
    audio_out = backend.text_to_speech(trans, lang_code)
    
    return text, emo, keywords, trans, audio_out

def process_qa(pdf_file, context_text, question):
    context = context_text
    if pdf_file:
        reader = PyPDF2.PdfReader(pdf_file)
        context = " ".join([p.extract_text() for p in reader.pages if p.extract_text()])
        
    if not context or not question:
        return "Please provide context (text or PDF) and ask a question.", "0%"
        
    ans, conf = backend.answer_question(context, question)
    return ans, str(conf)

with gr.Blocks(theme=theme, css=custom_css) as demo:
    gr.HTML('''
    <div class="title-box">
        <h1 class="title-text">✨ Neural Nexus AI</h1>
        <p class="subtitle">Ultimate Hybrid NLP Engine: Voice APIs, Neural Nets & Document Q&A.</p>
    </div>
    ''')
    
    with gr.Tabs():
        # TAB 1: ALL PIPELINE FEATURES (Voice, Emotion, Translate)
        with gr.TabItem("🎙️ Ultimate Multi-Feature Pipeline"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML("<div class='section-title'>1. Input Data</div>")
                    input_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎙️ Record Voice Note (API)")
                    input_text = gr.Textbox(label="📝 Or Type Text:", lines=3)
                    target_lang = gr.Dropdown(["French", "Urdu", "Spanish", "Arabic"], value="French", label="🌐 Translate To", elem_id="lang-dropdown")
                    submit_btn = gr.Button("🚀 Process Full Pipeline", variant="primary", size="lg")
                with gr.Column(scale=1):
                    gr.HTML("<div class='section-title'>2. Engine Outputs</div>")
                    out_raw = gr.Textbox(label="1. Transcribed Voice Note")
                    with gr.Row():
                        out_emo = gr.Textbox(label="2. Emotion (Deep Learning)")
                        out_key = gr.Textbox(label="3. Top Keywords (TF-IDF Lab)")
                    out_trans = gr.Textbox(label="4. Translated Text (API)")
                    out_audio = gr.Audio(label="5. Output Voice Note (API)", interactive=False)
                    
            submit_btn.click(process_pipeline, inputs=[input_audio, input_text, target_lang], outputs=[out_raw, out_emo, out_key, out_trans, out_audio])
            
        # TAB 2: QUESTION ANSWERING (RAG)
        with gr.TabItem("📚 Document Q&A (RAG)"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML("<div class='section-title'>Knowledge Retrieval</div>")
                    pdf_doc = gr.File(label="Upload Private Document (.pdf)", file_types=[".pdf"])
                    raw_context = gr.Textbox(label="Or Paste Raw Context", lines=4)
                    q_input = gr.Textbox(label="Ask a Question:", lines=2)
                    q_btn = gr.Button("🔍 Find Answer", variant="primary", size="lg")
                with gr.Column(scale=1):
                    gr.HTML("<div class='section-title'>Neural Analysis</div>")
                    ans_out = gr.Textbox(label="Extracted Answer (RoBERTa AI)", lines=3)
                    conf_out = gr.Textbox(label="Confidence Score")
                    
            q_btn.click(process_qa, inputs=[pdf_doc, raw_context, q_input], outputs=[ans_out, conf_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
