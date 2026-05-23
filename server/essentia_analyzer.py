#!/usr/bin/env python3
"""Essentia ML Feature Extractor — Server module.

Extracts voice/instrumental, mood, danceability, genre, and embedding features
from an audio file using Essentia + TensorFlow models.

Lifted from essentia_mac_indexer.py and adapted for single-file analysis.
"""

import gc
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _clear_memory():
    gc.collect()


# Discogs400 genre taxonomy (400 classes)
_GENRE_LABELS: List[str] = [
    "Blues---Boogie Woogie", "Blues---Chicago Blues", "Blues---Country Blues",
    "Blues---Delta Blues", "Blues---Electric Blues", "Blues---Harmonica Blues",
    "Blues---Jump Blues", "Blues---Louisiana Blues", "Blues---Modern Electric Blues",
    "Blues---Piano Blues", "Blues---Rhythm & Blues", "Blues---Texas Blues",
    "Brass & Military---Brass Band", "Brass & Military---Marches",
    "Brass & Military---Military", "Children's---Educational",
    "Children's---Nursery Rhymes", "Children's---Story", "Classical---Baroque",
    "Classical---Choral", "Classical---Classical", "Classical---Contemporary",
    "Classical---Impressionist", "Classical---Medieval", "Classical---Modern",
    "Classical---Neo-Classical", "Classical---Neo-Romantic", "Classical---Opera",
    "Classical---Post-Modern", "Classical---Renaissance", "Classical---Romantic",
    "Electronic---Abstract", "Electronic---Acid", "Electronic---Acid House",
    "Electronic---Acid Jazz", "Electronic---Ambient", "Electronic---Bassline",
    "Electronic---Beatdown", "Electronic---Berlin-School", "Electronic---Big Beat",
    "Electronic---Bleep", "Electronic---Breakbeat", "Electronic---Breakcore",
    "Electronic---Breaks", "Electronic---Broken Beat", "Electronic---Chillwave",
    "Electronic---Chiptune", "Electronic---Dance-pop", "Electronic---Dark Ambient",
    "Electronic---Darkwave", "Electronic---Deep House", "Electronic---Deep Techno",
    "Electronic---Disco", "Electronic---Disco Polo", "Electronic---Donk",
    "Electronic---Downtempo", "Electronic---Drone", "Electronic---Drum n Bass",
    "Electronic---Dub", "Electronic---Dub Techno", "Electronic---Dubstep",
    "Electronic---Dungeon Synth", "Electronic---EBM", "Electronic---Electro",
    "Electronic---Electro House", "Electronic---Electroclash",
    "Electronic---Euro House", "Electronic---Euro-Disco", "Electronic---Eurobeat",
    "Electronic---Eurodance", "Electronic---Experimental", "Electronic---Freestyle",
    "Electronic---Future Jazz", "Electronic---Gabber", "Electronic---Garage House",
    "Electronic---Ghetto", "Electronic---Ghetto House", "Electronic---Glitch",
    "Electronic---Goa Trance", "Electronic---Grime", "Electronic---Halftime",
    "Electronic---Hands Up", "Electronic---Happy Hardcore", "Electronic---Hard House",
    "Electronic---Hard Techno", "Electronic---Hard Trance", "Electronic---Hardcore",
    "Electronic---Hardstyle", "Electronic---Hi NRG", "Electronic---Hip Hop",
    "Electronic---Hip-House", "Electronic---House", "Electronic---IDM",
    "Electronic---Illbient", "Electronic---Industrial", "Electronic---Italo House",
    "Electronic---Italo-Disco", "Electronic---Italodance", "Electronic---Jazzdance",
    "Electronic---Juke", "Electronic---Jumpstyle", "Electronic---Jungle",
    "Electronic---Latin", "Electronic---Leftfield", "Electronic---Makina",
    "Electronic---Minimal", "Electronic---Minimal Techno",
    "Electronic---Modern Classical", "Electronic---Musique Concrète",
    "Electronic---Neofolk", "Electronic---New Age", "Electronic---New Beat",
    "Electronic---New Wave", "Electronic---Noise", "Electronic---Nu-Disco",
    "Electronic---Power Electronics", "Electronic---Progressive Breaks",
    "Electronic---Progressive House", "Electronic---Progressive Trance",
    "Electronic---Psy-Trance", "Electronic---Rhythmic Noise",
    "Electronic---Schranz", "Electronic---Sound Collage",
    "Electronic---Speed Garage", "Electronic---Speedcore", "Electronic---Synth-pop",
    "Electronic---Synthwave", "Electronic---Tech House", "Electronic---Tech Trance",
    "Electronic---Techno", "Electronic---Trance", "Electronic---Tribal",
    "Electronic---Tribal House", "Electronic---Trip Hop", "Electronic---Tropical House",
    "Electronic---UK Garage", "Electronic---Vaporwave",
    "Folk, World, & Country---African", "Folk, World, & Country---Bluegrass",
    "Folk, World, & Country---Cajun", "Folk, World, & Country---Canzone Napoletana",
    "Folk, World, & Country---Catalan Music", "Folk, World, & Country---Celtic",
    "Folk, World, & Country---Country", "Folk, World, & Country---Fado",
    "Folk, World, & Country---Flamenco", "Folk, World, & Country---Folk",
    "Folk, World, & Country---Gospel", "Folk, World, & Country---Highlife",
    "Folk, World, & Country---Hillbilly", "Folk, World, & Country---Hindustani",
    "Folk, World, & Country---Honky Tonk",
    "Folk, World, & Country---Indian Classical",
    "Folk, World, & Country---Laïkó", "Folk, World, & Country---Nordic",
    "Folk, World, & Country---Pacific", "Folk, World, & Country---Polka",
    "Folk, World, & Country---Raï", "Folk, World, & Country---Romani",
    "Folk, World, & Country---Soukous", "Folk, World, & Country---Séga",
    "Folk, World, & Country---Volksmusik", "Folk, World, & Country---Zouk",
    "Folk, World, & Country---Éntekhno", "Funk / Soul---Afrobeat",
    "Funk / Soul---Boogie", "Funk / Soul---Contemporary R&B",
    "Funk / Soul---Disco", "Funk / Soul---Free Funk", "Funk / Soul---Funk",
    "Funk / Soul---Gospel", "Funk / Soul---Neo Soul",
    "Funk / Soul---New Jack Swing", "Funk / Soul---P.Funk",
    "Funk / Soul---Psychedelic", "Funk / Soul---Rhythm & Blues",
    "Funk / Soul---Soul", "Funk / Soul---Swingbeat",
    "Funk / Soul---UK Street Soul", "Hip Hop---Bass Music", "Hip Hop---Boom Bap",
    "Hip Hop---Bounce", "Hip Hop---Britcore", "Hip Hop---Cloud Rap",
    "Hip Hop---Conscious", "Hip Hop---Crunk", "Hip Hop---Cut-up/DJ",
    "Hip Hop---DJ Battle Tool", "Hip Hop---Electro", "Hip Hop---G-Funk",
    "Hip Hop---Gangsta", "Hip Hop---Grime", "Hip Hop---Hardcore Hip-Hop",
    "Hip Hop---Horrorcore", "Hip Hop---Instrumental", "Hip Hop---Jazzy Hip-Hop",
    "Hip Hop---Miami Bass", "Hip Hop---Pop Rap", "Hip Hop---Ragga HipHop",
    "Hip Hop---RnB/Swing", "Hip Hop---Screw", "Hip Hop---Thug Rap",
    "Hip Hop---Trap", "Hip Hop---Trip Hop", "Hip Hop---Turntablism",
    "Jazz---Afro-Cuban Jazz", "Jazz---Afrobeat", "Jazz---Avant-garde Jazz",
    "Jazz---Big Band", "Jazz---Bop", "Jazz---Bossa Nova",
    "Jazz---Contemporary Jazz", "Jazz---Cool Jazz", "Jazz---Dixieland",
    "Jazz---Easy Listening", "Jazz---Free Improvisation", "Jazz---Free Jazz",
    "Jazz---Fusion", "Jazz---Gypsy Jazz", "Jazz---Hard Bop",
    "Jazz---Jazz-Funk", "Jazz---Jazz-Rock", "Jazz---Latin Jazz",
    "Jazz---Modal", "Jazz---Post Bop", "Jazz---Ragtime", "Jazz---Smooth Jazz",
    "Jazz---Soul-Jazz", "Jazz---Space-Age", "Jazz---Swing",
    "Latin---Afro-Cuban", "Latin---Baião", "Latin---Batucada", "Latin---Beguine",
    "Latin---Bolero", "Latin---Boogaloo", "Latin---Bossanova", "Latin---Cha-Cha",
    "Latin---Charanga", "Latin---Compas", "Latin---Cubano", "Latin---Cumbia",
    "Latin---Descarga", "Latin---Forró", "Latin---Guaguancó", "Latin---Guajira",
    "Latin---Guaracha", "Latin---MPB", "Latin---Mambo", "Latin---Mariachi",
    "Latin---Merengue", "Latin---Norteño", "Latin---Nueva Cancion",
    "Latin---Pachanga", "Latin---Porro", "Latin---Ranchera", "Latin---Reggaeton",
    "Latin---Rumba", "Latin---Salsa", "Latin---Samba", "Latin---Son",
    "Latin---Son Montuno", "Latin---Tango", "Latin---Tejano", "Latin---Vallenato",
    "Non-Music---Audiobook", "Non-Music---Comedy", "Non-Music---Dialogue",
    "Non-Music---Education", "Non-Music---Field Recording", "Non-Music---Interview",
    "Non-Music---Monolog", "Non-Music---Poetry", "Non-Music---Political",
    "Non-Music---Promotional", "Non-Music---Radioplay", "Non-Music---Religious",
    "Non-Music---Spoken Word", "Pop---Ballad", "Pop---Bollywood",
    "Pop---Bubblegum", "Pop---Chanson", "Pop---City Pop", "Pop---Europop",
    "Pop---Indie Pop", "Pop---J-pop", "Pop---K-pop", "Pop---Kayōkyoku",
    "Pop---Light Music", "Pop---Music Hall", "Pop---Novelty", "Pop---Parody",
    "Pop---Schlager", "Pop---Vocal", "Reggae---Calypso", "Reggae---Dancehall",
    "Reggae---Dub", "Reggae---Lovers Rock", "Reggae---Ragga", "Reggae---Reggae",
    "Reggae---Reggae-Pop", "Reggae---Rocksteady", "Reggae---Roots Reggae",
    "Reggae---Ska", "Reggae---Soca", "Rock---AOR", "Rock---Acid Rock",
    "Rock---Acoustic", "Rock---Alternative Rock", "Rock---Arena Rock",
    "Rock---Art Rock", "Rock---Atmospheric Black Metal", "Rock---Avantgarde",
    "Rock---Beat", "Rock---Black Metal", "Rock---Blues Rock",
    "Rock---Brit Pop", "Rock---Classic Rock", "Rock---Coldwave",
    "Rock---Country Rock", "Rock---Crust", "Rock---Death Metal",
    "Rock---Deathcore", "Rock---Deathrock", "Rock---Depressive Black Metal",
    "Rock---Doo Wop", "Rock---Doom Metal", "Rock---Dream Pop", "Rock---Emo",
    "Rock---Ethereal", "Rock---Experimental", "Rock---Folk Metal",
    "Rock---Folk Rock", "Rock---Funeral Doom Metal", "Rock---Funk Metal",
    "Rock---Garage Rock", "Rock---Glam", "Rock---Goregrind", "Rock---Goth Rock",
    "Rock---Gothic Metal", "Rock---Grindcore", "Rock---Grunge",
    "Rock---Hard Rock", "Rock---Hardcore", "Rock---Heavy Metal",
    "Rock---Indie Rock", "Rock---Industrial", "Rock---Krautrock",
    "Rock---Lo-Fi", "Rock---Lounge", "Rock---Math Rock",
    "Rock---Melodic Death Metal", "Rock---Melodic Hardcore", "Rock---Metalcore",
    "Rock---Mod", "Rock---Neofolk", "Rock---New Wave", "Rock---No Wave",
    "Rock---Noise", "Rock---Noisecore", "Rock---Nu Metal", "Rock---Oi",
    "Rock---Parody", "Rock---Pop Punk", "Rock---Pop Rock",
    "Rock---Pornogrind", "Rock---Post Rock", "Rock---Post-Hardcore",
    "Rock---Post-Metal", "Rock---Post-Punk", "Rock---Power Metal",
    "Rock---Power Pop", "Rock---Power Violence", "Rock---Prog Rock",
    "Rock---Progressive Metal", "Rock---Psychedelic Rock",
    "Rock---Psychobilly", "Rock---Pub Rock", "Rock---Punk",
    "Rock---Rock & Roll", "Rock---Rockabilly", "Rock---Shoegaze",
    "Rock---Ska", "Rock---Sludge Metal", "Rock---Soft Rock",
    "Rock---Southern Rock", "Rock---Space Rock", "Rock---Speed Metal",
    "Rock---Stoner Rock", "Rock---Surf", "Rock---Symphonic Rock",
    "Rock---Technical Death Metal", "Rock---Thrash", "Rock---Twist",
    "Rock---Viking Metal", "Rock---Yé-Yé", "Stage & Screen---Musical",
    "Stage & Screen---Score", "Stage & Screen---Soundtrack",
    "Stage & Screen---Theme",
]


def _get_top_genres(pred: Any, top_n: int = 5) -> List[Dict[str, Any]]:
    """Get top N genre labels from prediction vector."""
    indices = pred.argsort()[-top_n:][::-1]
    return [
        {"genre": _GENRE_LABELS[idx], "confidence": float(pred[idx])}
        for idx in indices
    ]


class EssentiaAnalyzer:
    """Wraps Essentia ML model inference for a single audio file."""

    def __init__(self, models_dir: Optional[Path] = None):
        import essentia.standard as es

        self.es = es
        models_dir = models_dir or self._default_models_dir()
        self.models_dir = Path(models_dir)
        if not self.models_dir.exists():
            raise FileNotFoundError(
                f"Essentia models directory not found: {self.models_dir}"
            )
        self._validate_models()

    @staticmethod
    def _default_models_dir() -> Path:
        env = os.getenv("ESSENTIA_MODELS_DIR")
        if env:
            return Path(env)
        # Default: same location as the original indexer script
        return Path("/Volumes/OWC Envoy Ultra/shared/music/essentia_mac_indexer/models")

    def _validate_models(self) -> None:
        required = [
            "voice_instrumental-vggish-audioset-1.pb",
            "msd-musicnn-1.pb",
            "mood_happy-msd-musicnn-1.pb",
            "mood_sad-msd-musicnn-1.pb",
            "mood_party-msd-musicnn-1.pb",
            "mood_relaxed-msd-musicnn-1.pb",
            "mood_aggressive-msd-musicnn-1.pb",
            "danceability-musicnn-msd-1.pb",
            "discogs-effnet-bs64-1.pb",
            "genre_discogs400-discogs-effnet-1.pb",
        ]
        missing = [m for m in required if not (self.models_dir / m).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing Essentia model files: {missing}"
            )

    def analyze(self, audio_path: Path, original_name: Optional[str] = None) -> Dict[str, Any]:
        """Run full Essentia ML pipeline on a single audio file.

        Returns a dict with voice/instrumental, mood, danceability,
        genre, embedding, BPM, and key features.
        """
        audio = self._load_audio(audio_path)
        duration = float(len(audio)) / 16000.0

        result: Dict[str, Any] = {
            "file_path": original_name or str(audio_path.name),
            "sample_rate": 16000,
            "duration_sec": duration,
        }

        result.update(self._analyze_voice_instrumental(audio))
        result.update(self._analyze_moods(audio))
        result.update(self._analyze_danceability(audio))
        result.update(self._analyze_effnet_and_genre(audio))
        result.update(self._analyze_native_features(audio))

        del audio
        _clear_memory()
        return result

    def _load_audio(self, path: Path) -> Any:
        try:
            return self.es.MonoLoader(filename=str(path), sampleRate=16000)()
        except Exception as exc:
            raise RuntimeError(f"Failed to load audio: {exc}") from exc

    def _analyze_voice_instrumental(self, audio: Any) -> Dict[str, Any]:
        try:
            model = self.es.TensorflowPredictVGGish(
                graphFilename=str(
                    self.models_dir / "voice_instrumental-vggish-audioset-1.pb"
                ),
                input="model/Placeholder",
                output="model/Sigmoid",
            )
            pred = model(audio)
            return {
                "voice_instrumental": {
                    "confidence": float(pred[0][1]),
                    "label": "voice" if pred[0][1] > 0.5 else "instrumental",
                }
            }
        except Exception as exc:
            return {"voice_instrumental": {"error": str(exc)}}

    def _analyze_moods(self, audio: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        musicnn_emb = None

        try:
            embedder = self.es.TensorflowPredictMusiCNN(
                graphFilename=str(self.models_dir / "msd-musicnn-1.pb"),
                input="model/Placeholder",
                output="model/dense/BiasAdd",
            )
            musicnn_emb = embedder(audio)
        except Exception as exc:
            return {"musicnn_embedding": {"error": str(exc)}}

        if musicnn_emb is not None:
            mood_models = [
                ("mood_happy", "mood_happy-msd-musicnn-1.pb"),
                ("mood_sad", "mood_sad-msd-musicnn-1.pb"),
                ("mood_party", "mood_party-msd-musicnn-1.pb"),
                ("mood_relaxed", "mood_relaxed-msd-musicnn-1.pb"),
                ("mood_aggressive", "mood_aggressive-msd-musicnn-1.pb"),
            ]

            for name, model_file in mood_models:
                try:
                    clf = self.es.TensorflowPredict2D(
                        graphFilename=str(self.models_dir / model_file),
                        input="model/Placeholder",
                        output="model/Softmax",
                    )
                    pred = clf(musicnn_emb)
                    avg_pred = pred.mean(axis=0)
                    result[name] = {"confidence": float(avg_pred[1])}
                except Exception as exc:
                    result[name] = {"error": str(exc)}

            del musicnn_emb
            _clear_memory()

        return result

    def _analyze_danceability(self, audio: Any) -> Dict[str, Any]:
        try:
            clf = self.es.TensorflowPredictMusiCNN(
                graphFilename=str(
                    self.models_dir / "danceability-musicnn-msd-1.pb"
                ),
                input="model/Placeholder",
                output="model/Sigmoid",
            )
            pred = clf(audio)
            avg_pred = pred.mean(axis=0)
            return {"danceability": {"confidence": float(avg_pred[1])}}
        except Exception as exc:
            return {"danceability": {"error": str(exc)}}

    def _analyze_effnet_and_genre(self, audio: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        effnet_emb = None

        try:
            embedder = self.es.TensorflowPredictEffnetDiscogs(
                graphFilename=str(self.models_dir / "discogs-effnet-bs64-1.pb"),
                output="PartitionedCall:1",
            )
            effnet_emb = embedder(audio)
        except Exception as exc:
            return {"effnet_embedding": {"error": str(exc)}}

        if effnet_emb is not None:
            # Mean pool across time frames: [n_frames, 1280] → [1280]
            result["embedding_discogs_effnet"] = [
                float(x) for x in effnet_emb.mean(axis=0)
            ]

            try:
                clf = self.es.TensorflowPredict2D(
                    graphFilename=str(
                        self.models_dir / "genre_discogs400-discogs-effnet-1.pb"
                    ),
                    input="serving_default_model_Placeholder",
                    output="PartitionedCall:0",
                )
                pred = clf(effnet_emb)
                avg_pred = pred.mean(axis=0)
                top_idx = int(avg_pred.argmax())
                result["genre_discogs400"] = {
                    "top_genres": _get_top_genres(avg_pred, top_n=5),
                    "index": top_idx,
                    "label": _GENRE_LABELS[top_idx],
                    "confidence": float(avg_pred.max()),
                }
            except Exception as exc:
                result["genre_discogs400"] = {"error": str(exc)}

            del effnet_emb
            _clear_memory()

        return result

    def _analyze_native_features(self, audio: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {}

        try:
            bpm, _, _, _, conf = self.es.RhythmExtractor2013(
                method="multifeature"
            )(audio)
            bpm_val = float(bpm[0]) if hasattr(bpm, "__len__") else float(bpm)
            conf_val = float(conf[0]) if hasattr(conf, "__len__") else float(conf)
            result["bpm"] = {"bpm": bpm_val, "confidence": conf_val}
        except Exception:
            pass

        try:
            key, scale, kconf = self.es.KeyExtractor(sampleRate=16000)(audio)
            result["key"] = {
                "key": key,
                "scale": scale,
                "confidence": float(kconf),
            }
        except Exception:
            pass

        return result
