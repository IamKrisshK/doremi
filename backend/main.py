from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import requests, os, replicate, traceback, text2emotion as te
from transformers import pipeline
from functools import lru_cache

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # list of allowed origins
    allow_credentials=False,
    allow_methods=["*"],        # allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],        # allow all headers
)
HF_TOKEN = os.getenv("HF_TOKEN")
REPLI_TOKEN = os.getenv("REPLI_TOKEN")
OPENAI_API_KEY = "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"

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

@app.get("/")
def home():
    return {"message": "Welcome to my backend!"}
    
@app.post("/generate")
async def generate_music(request: Request):
    data = await request.json()
    user_text = data.get("prompt", "relaxed")

    try:
        # Detect emotion from user text
        emotion = cached_emotion(user_text)
        prompt = mood_to_prompt(emotion)

        # -------------------------------
        # Try Replicate (Google Lyria 2)
        # -------------------------------
        try:
            client = replicate.Client(api_token=REPLI_TOKEN)
            output = client.run(
                "google/lyria-2",
                input={"prompt": prompt}
            )
            file_url = output[0] if isinstance(output, list) else output
            return {
                "status": "ok",
                "source": "replicate",
                "prompt": prompt,
                "emotion": emotion,
                "url": file_url
            }
        except Exception as e_repli:
            print("Replicate failed:", e_repli)
            print(traceback.format_exc())

        # -------------------------------
        # Fallback: OpenAI
        # -------------------------------
        try:
            import openai
            openai.api_key = OPENAI_API_KEY
            response = openai.Audio.create(
                model="gpt-4o-mini",
                prompt=prompt,
                response_format="url"
            )
            audio_url = response['data'][0]['url']
            return {
                "status": "ok",
                "source": "openai",
                "prompt": prompt,
                "emotion": emotion,
                "url": audio_url
            }
        except Exception as e_openai:
            print("OpenAI failed:", e_openai)
            print(traceback.format_exc())
            raise Exception("Both Replicate and OpenAI failed")

    except Exception as final_error:
        return {
            "status": "error",
            "message": "Music generation failed",
            "details": str(final_error)
        }
