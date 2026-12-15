# AnimalCLEF26 @ ZČU FAV: rozpoznávání jednotlivých zvířat

Semestrální práce z předmětu MPV, autor **David Král**.

Úloha: testovací fotky čtyř druhů (rys ostrovid, mlok skvrnitý, kareta obecná, ropušník texaský)
rozdělit do shluků tak, aby jeden shluk odpovídal jednomu jedinci. Počet jedinců předem neznáme.
Část z nich je známá z tréninkových fotek. Hodnotí se ARI zvlášť pro každý druh a výsledek je průměr přes všechny čtyři druhy.

| | Kaggle, veřejný leaderboard |
|---|---|
| Baseline organizátorů | 0.206 |
| Globální embedding MiewID + shlukování | 0.327 |
| + lokální párování vzoru (SIFT / LightGlue + RANSAC) | 0.696 |
| **+ fine-tuning MiewID (ArcFace) a želvy ≤ 5 fotek na shluk** (`outputs/submission_v3.csv`) | **0.743** |
| pro srovnání: vítěz původní soutěže AnimalCLEF 2026 (privátní LB) | 0.704 |

## Co je kde (odevzdání)

| Část | Kde |
|---|---|
| **Prezentace** | **Animovaná verze online: <https://claude.ai/artifact/8tPQ1cR8ZGnjbXJUC2QSjK>**. Stejná verze je i v [`presentation/index.html`](presentation/index.html): stáhnout složku `presentation/`, otevřít `index.html` v prohlížeči (potřebuje internet kvůli three.js). Ovládání: šipky nebo mezerník, F = celá obrazovka. Statická verze: [`presentation/slides.pdf`](presentation/slides.pdf). |
| **Kód** | `src/` (pipeline), `kernels/01_features/` (globální embeddingy), `exp/` (experimenty a validace), `pristup2/` (slepé cesty: VLM, ručně navržené vzory) |
| **Model** | tři dotrénované MiewID (`*.pt`) a předpočítané embeddingy v [GitHub Release v1.0](../../releases/tag/v1.0); `run.py` je stáhne sám |
| **Výsledek** | `outputs/submission_v3.csv` (odevzdáno na Kaggle, 0.74257), parametry `outputs/params_v3.json` |
| **Deník** | [`DENIK.md`](DENIK.md) (všechny kroky, slepé cesty a čísla), `kaggle_log.csv` (všechna odevzdání) |

## Spuštění v jednom kroku

```bash
git clone https://github.com/davekral/mpv-semestralka.git
cd mpv-semestralka
python run.py
```

Bez parametrů běží **rychlý režim**. Stáhne z Release předpočítané embeddingy (~400 MB), spočítá podobnosti a
shlukování a zapíše `outputs/submission.csv`. Nakonec ho porovná s odevzdaným `outputs/submission_v3.csv`.
Stačí CPU, nepotřebuje obrázky a trvá 1–2 minuty. Potřebuje jen `numpy pandas scipy scikit-learn`.
Očekávaný výstup:

```
LynxID2025           ARI 1.0000
SalamanderID2025     ARI 1.0000
SeaTurtleID2022      ARI 1.0000
TexasHornedLizards   ARI 1.0000
identical file: YES
```

> Repozitář je soukromý. Release assety se pak stahují přes GitHub CLI (`gh auth login`), o což se `run.py` postará sám.

### Plný výpočet z obrázků (GPU)

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
kaggle competitions download -c animal-clef-26-zcu-fav -p data   # Kaggle účet + přijatá pravidla soutěže
python run.py --full                        # ~1 h na RTX 5070, použije dotrénované váhy z Release
python run.py --full --train                # navíc znovu natrénuje 3 modely (+~35 min)
```

`--full` postupně spustí:

1. `kernels/01_features/features.py`: MegaDescriptor-L-384 a MiewID-msv3, embedding fotky i jejího zrcadlení (flip TTA)
2. `src/salamander_feats.py`: MiewID pro mloky v 8 natočeních
3. `src/embed_ft.py --all` (nebo `src/finetune.py`): MiewID dotrénovaný s ArcFace pro rysy, mloky a želvy
4. `src/lynx_local.py`: rysi, ALIKED + LightGlue na 50 nejbližších podle MiewID, RANSAC s fundamentální maticí
5. `src/salamander_local.py`: mloci, RootSIFT jen na žlutých skvrnách, mutual NN + ratio test, RANSAC
6. `src/lizard_local.py`: ještěrky, RootSIFT na břiše, RANSAC pro všechny dvojice
7. `src/predict.py --params outputs/params_v3.json`: kombinovaná podobnost a shlukování

Ověřeno v čisté kopii repozitáře (RTX 5070, 57 min). Embeddingy i lokální shody rysů a ještěrek vyšly bitově stejně.
Výsledek proti odevzdanému souboru: rys, želva a ještěrka ARI 1.000, mlok 0.989. RANSAC u mloků
používá 500 náhodných iterací, takže se u ~2 % dvojic počet inlierů liší o ±1. Přesně ty lokální shody,
ze kterých vzniklo odevzdání, jsou v `outputs/sal_local_pairs.csv` (rychlý režim je používá).

## Jak to funguje

Každý druh se řeší zvlášť a druh je dán v metadatech. Postup má tři kroky:

1. **Globální podobnost:** kosinová podobnost embeddingů. Kombinuje se původní MiewID a jeho verze dotrénovaná pro daný druh (ArcFace).
2. **Lokální párování vzoru:** klíčové body na vzoru zvířete a RANSAC, který ponechá jen shody s jednou
   konzistentní geometrickou transformací. Počet inlierů se přičte k podobnosti.
3. **Rozhodnutí, kdo je kdo:** testovací fotka dostane jméno známého jedince z galerie, pokud k němu má
   podobnost nad prahem. Zbylé fotky se seskupí hierarchickým shlukováním (average linkage) do nových jedinců.

| Druh | Podobnost | Shlukování |
|---|---|---|
| Rys | 0.25 MiewID + 0.75 dotrénovaný + 0.6 · ALIKED/LightGlue inliery | galerie (práh 0.9) + HAC |
| Mlok | 0.5 MiewID (max přes rotace) + 0.5 dotrénovaný + 0.8 · RootSIFT inliery | galerie (0.8) + HAC |
| Želva | MegaDescriptor + MiewID + dotrénovaný + bonus za stejné datum | HAC, nejvýš 5 fotek na shluk (struktura testu z overview článku) |
| Ještěrka | jen lokální párování (bez tréninkových dat) | souvislé komponenty grafu, hrana ≥ 12 inlierů (práh ze zrcadlového testu) |

Parametry jsou laděné na pseudo-testech z tréninkových dat (`data/val/`, splity 100–102) a vyhodnocené
na jiných splitech (0–4). Postup je v `src/localval.py`, `src/tune_*.py` a `DENIK.md`.

## Jedna nová fotka

`src/identify.py` rozhodne pro jednu fotku, jestli jde o známého jedince (vypíše nejlepší kandidáty), nebo o nového.
Potřebuje data a výstupy plného běhu.

```bash
python src/identify.py fotka.jpg --species salamander --view top
```

Přesnost změřená bez úniku dat (`exp/eval_identify.py`), správné rozhodnutí známý/nový:
želva 0.87, rys 0.85, mlok 0.68.

## Struktura repozitáře

```
run.py                  spuštění v jednom kroku
src/                    pipeline (predict, featury, lokální párování, fine-tuning, validace, identify)
kernels/01_features/    globální embeddingy (běží lokálně i jako Kaggle kernel)
exp/                    jednorázové experimenty a analýzy, build prezentace
pristup2/               slepé cesty: VLM jako soudce párů, ručně navržené vzory skvrn
data/                   metadata.csv, val/ (pseudo-test splity); obrázky se stahují z Kaggle
outputs/                parametry, odevzdané submission, předpočítané lokální shody (*_local_pairs.csv)
presentation/           prezentace (HTML + PDF)
DENIK.md                deník práce
```
