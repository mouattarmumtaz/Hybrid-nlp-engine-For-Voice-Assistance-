import speech_recognition as sr
from gtts import gTTS
from deep_translator import GoogleTranslator
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
import torch
import PyPDF2
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import os

# Ensure NLP packages are ready
packages = ['punkt', 'punkt_tab']
for p in packages:
    try: 
        nltk.data.find(f'tokenizers/{p}')
    except: 
        nltk.download(p, quiet=True)

class NLPBackend:
    def __init__(self):
        print("Loading Backend APIs and Deep Learning Models...")
        self.emotion = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=-1)
        self.qa_tokenizer = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")
        self.stt = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=-1)
        
    def transcribe(self, audio_path):
        """Speech to Text using Whisper Deep Learning"""
        try:
            return self.stt(audio_path)["text"]
        except Exception as e:
            return f"Audio Processing Error: {e}"
            
    def translate(self, text, dest):
        """Translation API"""
        try:
            return GoogleTranslator(source='auto', target=dest).translate(text)
        except Exception as e:
            return f"Translation Error: {e}"
            
    def text_to_speech(self, text, lang='en'):
        """Text to Speech Voice Note Generation API"""
        try:
            tts = gTTS(text=text, lang=lang)
            path = "output_voice.mp3"
            tts.save(path)
            return path
        except:
            return None
            
    def analyze_emotion(self, text):
        """Emotion Detection via DistilBERT"""
        result = self.emotion(text[:512])[0]
        return f"{result['label']} ({(result['score']*100):.1f}%)"
        
    def answer_question(self, context, question):
        """Extractive Q&A via RoBERTa using manual tensor extraction"""
        try:
            inputs = self.qa_tokenizer(question, context[:2000], return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = self.qa_model(**inputs)
            
            answer_start_index = outputs.start_logits.argmax()
            answer_end_index = outputs.end_logits.argmax()
            
            predict_answer_tokens = inputs.input_ids[0, answer_start_index : answer_end_index + 1]
            answer = self.qa_tokenizer.decode(predict_answer_tokens, skip_special_tokens=True)
            
            start_conf = torch.max(torch.softmax(outputs.start_logits, dim=-1)).item()
            end_conf = torch.max(torch.softmax(outputs.end_logits, dim=-1)).item()
            conf = (start_conf + end_conf) / 2
            
            if not answer.strip():
                return "Could not extract a specific answer.", "0%"
            return answer, f"{conf*100:.1f}%"
        except Exception as e:
            return f"Q&A Error: {e}", "0%"
        
    def get_keywords(self, text):
        """Mathematical Keyword Extraction (Classical NLP Lab feature)"""
        words = [w.lower() for w in word_tokenize(text) if w.isalnum()]
        if len(words) < 5: return "Text too short for keyword extraction."
        try:
            vectorizer = TfidfVectorizer(max_features=5, stop_words='english')
            vectorizer.fit_transform([" ".join(words)])
            return ", ".join(vectorizer.get_feature_names_out()).title()
        except:
            return "N/A"
