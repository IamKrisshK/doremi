from fastapi import FastAPI, Request
import requests, os, replicate, traceback, text2emotion as te
from transformers import pipeline
from functools import lru_cache

app = FastAPI()

HF_TOKEN = os.getenv("HF_TOKEN")
REPLI_TOKEN = os.getenv("REPLI_TOKEN")

HF_URL = "https://api-inference.huggingface.co/models/facebook/musicgen-small"
HF_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}
HF_EMO_URL = "https://api-inference.huggingface.co/models/bhadresh-savani/distilbert-base-uncased-emotion"
emotion_analyzer = None

def mood_to_prompt(user_input: str) -> str:
    mood = user_input.lower().strip()
    mood_map = {
        "happy": "an upbeat lo-fi beat with cheerful piano, bright synths, and bouncy rhythm",
        "excited": "fast-paced EDM track with rising synths, powerful kicks, and euphoric melody",
        "motivated": "energetic hip-hop beat with strong drums, brass hits, and inspiring melody",
        "confident": "modern trap beat with punchy 808s and swagger-filled bassline",
        "inspired": "cinematic orchestral piece with emotional strings and hopeful piano",
        "grateful": "soft acoustic track with warm guitar strums and peaceful rhythm",
        "optimistic": "breezy indie-pop with light percussion and sunlit melodies",
        "energetic": "driving pop-rock rhythm with bright guitar riffs and uplifting tempo",
        "joyful": "vibrant jazz tune with lively horns and rhythmic piano",
        "playful": "bouncy funk groove with quirky synths and cheerful bassline",
        "relaxed": "chill lo-fi music with soft drums, smooth guitar, and gentle ambiance",
        "peaceful": "slow ambient pads with flowing piano and natural background textures",
        "focused": "minimal electronic beat designed for studying and deep work",
        "melancholic": "soft piano with emotional violin and ambient reverb",
        "lonely": "sparse piano and reverb-heavy synths evoking solitude",
        "nostalgic": "vintage piano and tape-textured lo-fi drums evoking childhood memories",
        "serene": "ethereal ambient layers with distant choral voices and soft reverb",
        "reflective": "emotional piano solo with gradual tempo and intimate tone",
        "calm": "slow lo-fi rhythm with airy synths and mellow guitar",
        "sleepy": "gentle ambient tones and long fading textures for relaxation",
        "angry": "heavy rock track with distorted guitars and aggressive drums",
        "determined": "epic cinematic track with driving percussion and bold brass",
        "anxious": "dark ambient texture with evolving drones and tense soundscape",
        "powerful": "strong orchestral theme with brass and cinematic intensity",
        "furious": "fast metal-inspired rhythm with sharp guitars and pounding drums",
        "fearful": "low-pitched ambient drones with glitchy distortion and echoing tones",
        "dark": "moody trap instrumental with deep bass and eerie atmosphere",
        "rebellious": "punk-inspired beat with distorted guitar and aggressive tempo",
        "intense": "fast-paced orchestral score with rising tension and rapid percussion",
        "epic": "massive cinematic soundtrack with choirs and heroic brass",
        "romantic": "soft acoustic guitar with emotional chords and subtle percussion",
        "heartbroken": "slow piano melody with melancholic strings and emotional reverb",
        "hopeful": "uplifting piano and cinematic strings evoking renewal and resilience",
        "sad": "slow, emotional piano with sparse percussion and deep ambience",
        "bittersweet": "gentle lo-fi tune mixing happy chords with melancholic undertones",
        "comforted": "soft lo-fi guitar chords under warm synth pads and calm textures",
        "grieving": "solo cello and distant piano in a minimal, emotional arrangement",
        "intimate": "soft jazz trio with warm piano, light drums, and gentle bass",
        "study": "steady lo-fi track with mellow beats and smooth background textures",
        "workout": "energetic pop or EDM beat with consistent tempo for motivation",
        "sleep": "slow ambient composition with long reverb tails and soothing soundscape",
        "party": "dance-pop anthem with lively tempo, catchy vocals, and dynamic percussion",
        "chill": "mellow lo-fi instrumental with deep kick, vinyl crackle, and dreamy pads",
        "focus": "smooth electronic instrumental with repetitive, calming rhythm",
        "gaming": "retro synthwave with pulsing bassline and arcade-style melodies",
        "coding": "ambient techno with steady tempo and evolving sound layers",
        "meditation": "pure ambient drone with slow fade-ins and subtle environmental noise",
        "travel": "world-inspired melody with acoustic instruments and rhythmic hand drums",
        "running": "energetic beat with consistent 120–130 BPM rhythm and motivational tone",
        "reading": "soft background instrumental with warm piano and ambient textures",
        "rainy": "slow piano melody with soft percussion and rain-like ambience"
    }

    for key in mood_map:
        if key in mood:
            return mood_map[key]
    return f"a {mood} inspired track blending emotional piano, evolving synths, and ambient textures"


emotion_cache = {}
@lru_cache(maxsize=32)
def cached_emotion(text: str):
    text = text.lower().strip()
    if text in emotion_cache:
        return emotion_cache[text]

    try:
        res = requests.post(HF_EMO_URL, headers=HF_HEADERS, json={"inputs": text}, timeout=6)
        if res.status_code == 200:
            data = res.json()
            label = data[0][0]['label'] if data and isinstance(data[0], list) else "neutral"
            emotion_cache[text] = label
            return label
    except:
        pass

    emo_scores = te.get_emotion(text)
    if not any(emo_scores.values()):
        return "neutral"
    top = max(emo_scores, key=emo_scores.get)
    emotion_cache[text] = top
    return top

emotion_analyzer = None
def get_emotion_model():
    global emotion_analyzer
    if emotion_analyzer is None:
        print("Loading emotion model...")
        emotion_analyzer = pipeline(
            "text-classification",
            model="bhadresh-savani/distilbert-base-uncased-emotion",
            top_k=None
        )
        print("Emotion model loaded successfully.")
    return emotion_analyzer
@app.route("/")
def home():
    return """
    <!doctype html>
    <html>
      <head>
        <title>Backend Landing Page</title>
        <style>
          body { font-family: Arial; text-align: center; margin-top: 10%; }
          h1 { color: #007bff; }
          a { margin: 0 10px; color: #007bff; text-decoration: none; }
          a:hover { text-decoration: underline; }
        </style>
      </head>
      <body>
        <h1>Welcome to Doremi Backend</h1>
        <p>This is the landing page of Doremi API backend.</p>
        <nav>
          <a href="/">Home</a>
          <a href="/api-data">API Data</a>
          <a href="/healthz">Health</a>
        </nav>
      </body>
    </html>
    """
    
@app.post("/generate")
async def generate_music(request: Request):
    data = await request.json()
    user_text = data.get("mood") or data.get("prompt", "relaxed")

    try:
        emotion = cached_emotion(user_text)
        print(f"Final detected emotion: {emotion}")
        prompt = mood_to_prompt(emotion)
        print(f"Music prompt: {prompt}")

        print("Generating music via Hugging Face...")
        hf_response = requests.post(HF_URL, headers=HF_HEADERS, json={"inputs": prompt}, timeout=90)

        if hf_response.status_code == 200 and hf_response.content:
            os.makedirs("static", exist_ok=True)
            output_path = "static/output.wav"
            with open(output_path, "wb") as f:
                f.write(hf_response.content)
            print("Hugging Face success.")
            return {"status": "ok", "source": "huggingface", "emotion": emotion, "prompt": prompt, "url": "/static/output.wav"}

        else:
            print(f"HF returned {hf_response.status_code}: {hf_response.text}")
            raise Exception("Hugging Face failed or empty response")

    except Exception as e:
        print(f"Hugging Face failed: {e}")
        print(traceback.format_exc())
        try:
            print("Trying Replicate fallback...")
            client = replicate.Client(api_token=REPLI_TOKEN)
            output = client.run(
                "facebook/musicgen:latest",
                input={"prompt": prompt}
            )
            if isinstance(output, list) and len(output) > 0:
                print("Replicate success.")
                return {"status": "ok", "source": "replicate", "emotion": emotion, "prompt": prompt, "url": output[0]}
            raise Exception("Replicate output invalid")

        except Exception as repli_error:
            print(f"Replicate failed: {repli_error}")
            print(traceback.format_exc())
            return {
                "status": "error",
                "message": "Both Hugging Face and Replicate failed.",
                "details": str(repli_error),
                "emotion": emotion
            }
