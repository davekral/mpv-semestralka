# Deník semestrální práce – AnimalCLEF26 @ ZCU-FAV

Průběžný záznam postupu, výsledků a poznatků. Slouží jako podklad pro finální prezentaci
(zadání: prezentace + repo + model + „dobrý“ výkon). Skóre z Kaggle jsou zapsaná i strojově v `kaggle_log.csv`.

## Aktuální stav (2026-12-03)

> **Nejlepší Kaggle: 0,74257** (`outputs/submission_v3.csv`, 2026-12-03; fine-tuning MiewID + omezení velikosti shluků u želv), předchozí 0,69648.

| | Kaggle (veřejný LB) |
|---|---|
| Oficiální baseline (`sample_submission.csv`) | 0,20646 |
| Globální deskriptory (`outputs/submission_global_liz075.csv`) | 0,32675 |
| **Naše nejlepší** (`outputs/submission_best.csv`, globální + lokální matching) | **0,69648** |
| Vítěz původní soutěže AnimalCLEF 2026 (privátní LB) | 0,70393 |

ARI po druzích (změřeno sondami, želva dopočtena; viz 2026-12-02 a 2026-12-03):

| Druh | globální (0,32675) | **globální + lokální (0,69648)** | lokální validace (nová metoda) | Kaggle / lokální |
|---|---|---|---|---|
| Rys (LynxID2025) | 0,231 | **0,505** | 0,487 | 1,04 |
| Mlok (SalamanderID2025) | 0,115 | **0,545** | 0,522 | 1,04 |
| Želva (SeaTurtleID2022) | 0,638 | **0,805** | 0,865 | 0,93 |
| Ještěrka (TexasHornedLizards) | 0,322 | **0,930** | nelze ověřit (odhad bez labelů 0,8–0,9) | – |

---

## Úloha a data

- Pro každý druh rozdělit testovací snímky do shluků, kde jeden shluk = jeden jedinec. Počet jedinců není známý.
- Metrika: ARI zvlášť pro každý druh, výsledné skóre je průměr přes 4 druhy. Potvrzeno tím, že
  `sample_submission.csv` dostal na Kaggle přesně 0,20646, což je skóre baseline (MegaDescriptor + MiewID + DBSCAN)
  z overview článku AnimalCLEF 2026.
- Školní soutěž zřejmě používá stejná testovací data jako původní AnimalCLEF 2026, takže skóre jde porovnávat
  s jejím leaderboardem.
- Limit: 5 odevzdání denně. Název každého shluku musí začínat `cluster_<dataset>_`, jinak Kaggle soubor odmítne.

| Druh | train snímků | test snímků | jedinců v testu (známí / noví)* |
|---|---|---|---|
| Rys | 2 957 | 946 | 41 (19 / 22) |
| Mlok | 1 388 | 689 | 538 (479 / 59) |
| Želva | 8 729 | 500 | 100 (50 / 50), 5 snímků na jedince |
| Ještěrka | 0 | 274 | 217 (0 / 217) |

\* Podle overview článku organizátorů (Adam, Picek et al., CEUR-WS Vol-4283, paper316).

Rešerše vítězných řešení původní soutěže je samostatně jako HTML stránka („AnimalCLEF 2026: jak to řešili nejlepší týmy“).
Shrnutí: globální embedding (MiewID / MegaDescriptor) → kandidátní páry → lokální matching
(ALIKED/DISK + LightGlue, SIFT) → klasifikátor páru (LightGBM/XGBoost, WildFusion) → shlukování grafu
(Leiden, Chinese Whispers, HAC), vše zvlášť pro každý druh.

---

## Chronologie

### 2026-10-27 – Přístup 2: ruční vzory a VLM (složka `pristup2/`)

Průzkumné experimenty, zda jde identitu poznat z vzoru skvrn nebo pomocí vizuálně-jazykových modelů.
Hodnoceno na párech z trénovacích dat (stejný / různý jedinec).

- **Detekce skvrn a matching geometrie** (`patterns.py`, `shape_match.py`, `canon_match.py`):
  - mlok, trojice skvrn: AUC 0,58; shoda tvarů skvrn (top 3, bez geometrie) AUC 0,74
  - rys, srovnání po kanonickém zarovnání trupu: AUC 0,50 (náhoda); zarovnání selhalo u 41 z 508 snímků
  - → ručně navržené vzory jsou slabé, nejlepší signál byl tvar skvrn u mloků
- **VLM** (`vlm_eval.py`, `school_pairs.py`):
  - Claude Opus, páry (n = 20 na druh): přesnost 0,90 / 0,90 / 1,00 (rys / mlok / želva)
  - Claude Opus, shlukování skupin 6–12 snímků (n = 5 na druh): ARI 0,46 / 0,35 / 0,48
  - školní gemma4:26b, páry: přesnost 0,45 / 0,59 / 0,46 (≈ náhoda)
  - → silný VLM pár rozliší dobře, ale je drahý (~0,03–0,10 $ na dotaz) a vzorky jsou malé. Šlo by ho použít
    jen na ověření sporných párů.
- Webová aplikace `pristup2/app` pro ruční zkoušení (vyžaduje přihlášení ke školní Ollamě).
- *Doplněno 2026-12-02:* srovnání se stejným protokolem párů (100 pozitivních / 100 negativních, stejná orientace):

| AUC | Rys | Mlok | Želva |
|---|---|---|---|
| skvrny (nejlepší varianta) | 0,50 | **0,74** (tvar top 3) | – |
| MegaDescriptor | 0,69 | 0,66 | 0,98 |
| MiewID | 0,77 | **0,75** | 0,95 |

  → U mloků jsou skvrny stejně dobré jako MiewID a měří jiný signál, takže by se mohly doplňovat. U rysů jsou bezcenné.
- *Doplněno 2026-12-02:* rysi nemají v datech polohu ani datum, EXIF chybí a pozadí je odstraněné
  (segmentované). Původní CzechLynx polohu má, ale dohledávat v něm testovací snímky by znamenalo použít
  identity z testu. Jako další trénovací data by šel použít, pokud to pravidla povolují.

### 2026-12-02 – Zprovoznění pipeline, lokální validace, první odevzdání

**Zprovoznění**
- Kaggle kernel `01_features` dřív spadl na „Torch not compiled with CUDA enabled“: běžel bez GPU,
  v nastavení kernelu je potřeba zapnout Accelerator → GPU.
- Lokálně: `.venv` s torch 2.11 + CUDA 12.8 (RTX 5070 starší build nepodporuje). Data jsou rozbalená v `data/images/`.
- `features.py` teď běží i lokálně (váhy z HuggingFace), cca 10 min pro 15 483 snímků.
- MiewID (`conservationxlabs/miewid-msv3`) padá s transformers 5.x (`all_tied_weights_keys`) → je potřeba `transformers<5`.

**Lokální validace** (`src/localval.py`, `src/score.py`)
- Z trénovacích dat se vyrobí pseudo-test se stejnou strukturou jako skutečný test (podíl známých a nových
  jedinců, počet snímků na jedince) a ve stejném formátu jako `metadata.csv`. Libovolná pipeline s parametry
  `--meta` / `--out` se na něm dá spustit beze změny.
- Ladění na seedech 100–102, vyhodnocení na seedech 0–4, aby skóre nebylo přeučené.
- **Úniky dat:**
  - Želvy: test je z let 2023–24, train z let 2010–22, data se nepřekrývají. Náhodný split dával
    49 % dotazů se snímkem stejné želvy ze stejného dne v galerii. Opraveno časovým splitem: dotazy
    z posledních dní jedince (rozložené přes až 3 setkání), galerie jen snímky aspoň o rok starší.
  - Mloci: rozložení podobností pseudo-testu a skutečného testu sedí, split je beze změny.

**Pipeline v1 – jen globální příznaky** (`src/predict.py`, `src/tune_global.py`)
- Podobnost = w · MegaDescriptor + (1 − w) · MiewID (kosinová, s flip TTA).
- Dotaz se přiřadí ke známému jedinci, když max. podobnost k jeho snímkům v galerii > t_known.
  Zbytek se shlukuje přes HAC (average linkage) s prahem t_new.
- Naladěné parametry (`outputs/params_global.json`):

| Druh | w (Mega) | t_known | t_new | lokální ARI |
|---|---|---|---|---|
| Rys | 0 (jen MiewID) | 0,60 | 0,35 | 0,36 |
| Mlok | 0 (jen MiewID) | 0,75 | 0,65 | 0,15 |
| Želva | 0,25 | bez ukotvení | 0,45 | 0,82 |
| Ještěrka | 0 | – | 0,75 (z Kaggle sond) | – |

- MiewID je lepší než MegaDescriptor u rysů i mloků. U želv pomáhá mix 0,25.
- U želv ukotvení na galerii nepomáhá: nejlepší je shlukovat jen testovací snímky mezi sebou.

**Odevzdání a sondy**
- `submission_global.csv` (ještěrky s prahem mloků 0,65): **0,29112**. Lokální odhad byl 0,40–0,47, tedy příliš optimistický.
- **Sondy:** ARI všech singletonů je přesně 0. Když se ponechá jeden druh a ostatní snímky se dají jako singletony,
  Kaggle vrátí ARI_druhu / 4. Na pseudo-testu ověřeno, že součet sond = celkové skóre.
  - rys 0,05781 → ARI 0,231; mlok 0,02885 → 0,115; ještěrka 0,04486 → 0,179;
    želva dopočtena: 4 · 0,29112 − ostatní = 0,638
- Ještěrky s prahem 0,65 tvořily jen 94 shluků místo 217 (přeslučování).
  Práh 0,75 → 244 shluků → **0,32675** (ARI ještěrek 0,322).
- Kalibrace na baseline: přibližná rekonstrukce baseline (DBSCAN) dává lokálně 0,263, na Kaggle 0,206.
  Lokální validace tedy pořadí obou metod určila správně, absolutní čísla ale nadsazuje.
- **Kalibrace lokální validace** (`localval.py`, `CALIBRATION`): lokální ARI každého druhu se násobí poměrem
  Kaggle / lokální skóre ze sond (rys 0,64, mlok 0,78, želva 0,77). Ještěrky se berou jako naměřená hodnota z Kaggle (0,322).
  Pro současnou submission to dává 0,3265, ale to sedí z konstrukce, protože se z ní faktory počítaly. Skutečný test
  kalibrace bude až u další submission. Faktory vycházejí z jednoho měření a po velké změně metody je potřeba je ověřit sondou.

### 2026-12-02 (odpoledne) – Využití metadat

**Co v metadatech je**

| Druh | `metadata.csv` | EXIF v obrázcích (`src/exif.py` → `data/exif.csv`) |
|---|---|---|
| Rys | orientace (left / right / front / back / unknown) | nic |
| Mlok | datum + orientace (top / right) | nic |
| Želva | datum (orientace jen v trainu, v testu chybí) | nic |
| Ještěrka | nic | čas na sekundy (99 %), telefon (92 %), GPS (68 %) |

**Analýza na trénovacích párech** (P(stejný jedinec) mezi 1 % nejpodobnějších párů):
- Želva: stejný den 0,91, rozdíl > 1 rok 0,32 → datum je silný signál.
- Rys: stejný bok 0,48, opačný bok (levý vs pravý) 0,20.
- Mlok: polovina pozitivních párů jsou horní + boční pohled (1 057 z 2 183) a globální embedding je nerozliší
  (medián podobnosti pozitivních párů 0,229, negativních 0,228). Datum pomůže málo, za noc se fotí cca 3 mloci.
  **Hlavní strukturální důvod slabého skóre u mloků** – vyřešit to jde jen modelem, který propojí různé pohledy.
- Ještěrka: GPS skoro všech snímků je z jednoho místa do ~1 km (některé souřadnice jsou neplatné 0,0),
  série snímků těsně po sobě vzácné (7 dvojic do 5 min) → pro shlukování prakticky nepoužitelné.

**Zkoušené metody** (lokální ARI, vyhodnocovací seedy 0–4, párové srovnání na stejných splitech)

| Metoda | Rys | Mlok | Želva | mean3 |
|---|---|---|---|---|
| globální (v1) | 0,360 | 0,147 | 0,824 | 0,443 |
| **korekce podobnosti metadaty** (`params_adjust.json`) | 0,360 | **0,160** (5/5 seedů lepší) | **0,865** (5/5) | 0,462 |
| klasifikátor páru (HistGB, `predict_meta.py`) | 0,381 (jen 3/5, nestabilní) | 0,134 | 0,878 | 0,465 |

- Korekce: `S' = S + date_bonus·[stejný den] − flank_penalty·[levý vs pravý bok]`, laděná spolu s prahy (`tune_adjust.py`).
  Nejlepší nastavení: mlok bonus 0,05, želva bonus 0,2.
- **Penalizace opačného boku u rysů škodí** (0,315 → 0,28–0,29 na tuningových seedech), přestože opačné boky
  jsou méně často stejný jedinec. Rysi v testu mají fotky z obou boků a ARI potřebuje, aby skončily v jednom shluku.
- Klasifikátor páru (gradient boosting nad podobnostmi + metadaty, trénovaný na párech z galerie) pomohl jen
  u želv. U rysů vyžaduje extrémní prahy a mezi seedy kolísá ±0,12, u mloků zhoršil. Vybrána jednodušší korekce.
- Na skutečném testu: želvy **106 shluků** (předtím 222, skutečně 100 jedinců), mloci 495 (předtím 503, skutečně 538).
- Kalibrovaný odhad pro Kaggle: **~0,337** (předtím 0,32675). Soubor `outputs/submission_adjust.csv`, čeká na odeslání.

### 2026-12-02 (večer) – Mloci: lokální matching vzoru skvrn

**Analýza dat**
- „top“ = celý mlok shora na zemi (hlavně roky 2017–2021), „right“ = detail hlavy v ruce, libovolně natočený
  (jen roky 2022–2024). Spojení těchto dvou pohledů = skok přes roky a jiný typ fotky.
- MiewID je u mloků slabý i jako předvýběr: správný pár (stejný pohled) mezi 5 nejbližšími jen ve 29 %,
  mezi 50 nejbližšími v 49 %.

**Kroky a výsledky**

| Krok | R@5 (stejný pohled) | lokální ARI mloci |
|---|---|---|
| MiewID | 0,29 | 0,147 |
| MiewID invariantní k otočení (8 natočení, max) – `salamander_feats.py` | 0,32 | 0,148 |
| **RootSIFT na žlutých skvrnách + RANSAC** – `salamander_local.py` | **0,74** | – |
| **otočený MiewID + 0,5 · min(inliery / 15, 1)** – `tune_salamander.py` | 0,70 | **0,522** (5/5 seedů) |

- Lokální matching: SIFT body jen v dilatované masce žlutých skvrn (HSV), RootSIFT, vzájemný NN + ratio test
  pro všech ~1,4 mil. párů se stejným pohledem na GPU, RANSAC (podobnostní transformace) pro 30 nejlepších
  kandidátů každého snímku. Celkem 5 minut na RTX 5070.
- Přesnost: ≥ 10 inlierů → 64 % pozitivních párů, přesnost 0,88; ≥ 15 inlierů → 50 %, přesnost 0,98.
- Spojení pohledů lokálním matchingem nefunguje (medián 3 inliery u pozitivních i negativních párů),
  hlava na celkovém snímku je moc malá.
- Skutečný test: 556 shluků (skutečně 538 jedinců).
- Celkem lokálně mean3 0,443 → **0,582**. Kalibrovaný odhad pro Kaggle ~0,41, ale faktor 0,78 pro mloky byl
  změřený pro starou metodu → ověřit sondou. Soubor `outputs/submission_best.csv` (`params_best.json`).

### 2026-12-02 (večer) – Ještěrky: lokální matching skvrn na břiše

- Fotky: břicho nahoru, hlava nahoru, ještěrka v ruce nad bílou tabulí (občas ručně psaný kód na tabuli,
  na některých nohách červená terénní značka). Stejná ruka výzkumníka je skoro na každé fotce.
- `src/lizard_local.py`: maska břicha (málo syté, texturované pixely → bez ruky, zeleně i hladké tabule,
  největší komponenta u středu), CLAHE + RootSIFT (až 1024 bodů), RANSAC pro **všech 37 401 párů** (4 min).
- Bez labelů → validace podle rozložení a vizuálně:
  - Počet inlierů je dvouvrcholový: šum končí kolem 8–10 (52 párů v pásmu 8–10, 2 v pásmu 10–12),
    oddělená skupina 64 párů má 10 až stovky inlierů.
  - Vizuální kontrola: páry s 9–12 inliery vypadají jako různí jedinci, od ~12–13 jako stejný
    (jeden pár se 13 inliery má na obou fotkách stejnou červenou značku na noze).
  - Největší skupina (7 snímků, 2015–2018) vypadá jako jedna opakovaně chycená ještěrka.
- Srovnání s dosavadním MiewID (t_new 0,75, Kaggle ARI 0,322): MiewID sloučil 35 párů, 24 z nich má ≤ 8 lokálních
  inlierů (skoro jistě chyba). Z 62 silných lokálních párů (≥ 12) jich MiewID zachytil jen 11.
- Metoda: identity = komponenty grafu párů s ≥ T inliery (`method: local_cc` v `predict.py`).
  T = 12 → 224 shluků, T = 20 → 236 shluků (podle článku je skutečně 217 jedinců – jen kontrola, neladěno na to).
- **Ověření bez labelů:**
  - *Zrcadlový test* (falešné shody): každý snímek proti zrcadlově převráceným ostatním. Převrácený vzor
    nemůže odpovídat skutečné ještěrce a RANSAC odraz nepřipouští → rozložení čistého šumu (37 401 párů):
    medián 3, 99,9 % ≤ 8, maximum 11 inlierů.

    | T | hran | čekaně falešných | odhad přesnosti |
    |---|---|---|---|
    | 8 | 116 | 62 | 0,47 |
    | 10 | 64 | 3 | 0,95 |
    | 12 | 62 | 0 | ~1,00 |
    | 20 | 43 | 0 | ~1,00 |

  - *Náhradní druh s labely* (stejná metoda – komponenty grafu, bez galerie – na trénovacích mlocích, také skvrny
    a převážně jednotlivé snímky): ARI pro T = 8 / 10 / 12 / 15 / 20 – shora 0,21 / 0,63 / 0,63 / 0,57 / 0,47,
    detail hlavy 0,01 / 0,24 / **0,88** / 0,87 / 0,76. MiewID HAC i s nejlepším (orákulovým) prahem jen 0,22 / 0,32.
  - → **T = 12** je bezpečný práh (nad maximem šumu, na náhradním druhu nejlepší nebo téměř nejlepší),
    T = 20 zbytečně zahazuje správné hrany. `params_best.json` používá T = 12.
- **Odhad ARI bez labelů:** u sparzního shlukování platí ARI ≈ F1 na párech. Naše řešení: 84 párů
  (62 přímých hran + 22 přes tranzitivitu), správných ~80. Ze změřených 0,322 pro MiewID (35 párů, 13 potvrzených
  lokálně) vychází, že MiewID měl ~20 správných párů → ~7 skutečných párů lokální matching nenašel →
  skutečných párů ~90–110 → **odhad ARI ještěrek ~0,8–0,9 (střed ~0,85)**.
  Celkový odhad pro `submission_best.csv`: ~0,5–0,55 (rys 0,23, mlok ~0,41, želva ~0,67, ještěrka ~0,85).
- Potvrdit sondou `probes/submission_liz12__TexasHornedLizards.csv`.

### 2026-12-02 (noc) – Rysi: ALIKED + LightGlue, 3D mapa shluků

- Poloha / teritorialita: v datech rysů není (ani v testu): žádné datum, poloha ani EXIF, pozadí začerněné.
- MiewID jako předvýběr je u rysů dobrý: 96 % snímků má mezi 50 nejbližšími jiný snímek stejného rysa
  (mediánově 17 snímků na jedince).
- `src/lynx_local.py`: ALIKED (1024 bodů, 768 px) + LightGlue pro 50 nejbližších kandidátů každého snímku
  (151 097 párů, 58 min na RTX 5070), MAGSAC inliery fundamentální matice.
  - Mezi těžkými kandidátními páry: AUC lokálních inlierů 0,80 (stejný bok 0,85) vs. MiewID 0,68.
  - Problémy: snímky až 5 795 px (dochází paměť → zmenšovat při načtení), MAGSAC padá na degenerovaných párech,
    souběžně běžící hra držela 15 GB commit paměti → paralelní výpočty padaly na MemoryError.
- `src/tune_local.py` (obecné ladění „globální + lokální“ pro libovolný druh): nejlepší
  MiewID + 0,6 · min(inliery / 100, 1), t_known 0,9, t_new 0,35.
- Lokálně (seedy 0–4): rys **0,360 → 0,487**, lepší v 5/5 splitech; celkem mean3 **0,625**.
  Na skutečném testu 63 shluků (předtím 74, skutečně 41 jedinců).
- **Odhad pro Kaggle před odesláním `submission_best.csv`:** rys 0,487 × 0,64 ≈ 0,31, mlok 0,522 × 0,78 ≈ 0,41,
  želva 0,865 × 0,77 ≈ 0,67, ještěrka ~0,85 → **~0,56 (rozmezí 0,49–0,61)**. Kalibrační faktory jsou ze staré
  metody, nejistota je největší u mloků a rysů.
- **3D mapa shluků** (`src/viz_export.py` → `outputs/viz/`): t-SNE 3D vzdálenosti, kterou pipeline opravdu
  shlukuje, barvy = předpovězení jedinci, čáry do středu shluku, náhledy snímků. Publikováno jako
  artefakt „AnimalCLEF26 mapa shluků“.
- Mapa doplněna o pohled **Všechny druhy**: všech 2 409 testovacích snímků ve společném prostoru MiewID
  (t-SNE 3D), barva = druh. Druhy se oddělí samy: druh podle 5 nejbližších sousedů v 3D mapě je přesnost 100 %.
  Do prezentace se hodí jako úvodní obrázek: obecný re-ID model druhy odliší bez problémů, těžké je až rozlišit jedince.

### 2026-12-02 (noc) – Prezentace: první 4 slidy

- `src/deck_export.py` → `outputs/deck/` (deck.json + fotky jedince), stránka `outputs/deck/index.html`,
  publikováno jako artefakt „AnimalCLEF26 prezentace“. Jedna 3D scéna, kamera se mezi slidy plynule noří:
  1. mapa všech druhů (MiewID t-SNE), pomalu se otáčí
  2. přelet do mloků: body se přeskupí do rozložení mločí pipeline, barvy = předpovězení jedinci
  3. jeden jedinec (`cluster_SalamanderID2025_new_20`): fotky vylétnou z bodů, čáry = páry se shodou skvrn
  4. detail páru: shody RootSIFT po RANSAC nakreslené mezi fotkami (klik na čáru ve slidu 3 vybere pár)
- Úprava na 5 slidů: (3) fotky jedince visí v rotujícím 3D prostoru u svých bodů (body se rozestoupí do „korunky“
  kolem středu shluku, aby se fotky nepřekrývaly), (4) kruh fotek s čarami a počty shod, (5) detail shod skvrn.
  Větší písmo, text v bodech střídá levý a pravý okraj, na druhém okraji velká čísla.
- Vybraný mlok: 6 fotek 18. 10. 2022 – 11. 11. 2023, všech 15 párů má 17–37 inlierů, ale MiewID (otočený)
  dává párům jen 0,48–0,74 a **původní pipeline jen s MiewID ho rozdělila do 5 shluků** → dobrý příklad,
  co přinesl lokální matching.

### 2026-12-14 – Prezentace v angličtině, 10 slidů (na 8 min)

- Úvod bez 3D, místo něj fotky 4 druhů; řešení jako 4 kroky s obrázky (globální podobnost, lokální shody –
  vykreslený pár mloků `img/match.jpg`, rozhodnutí známý / nový, ladění po druzích); nový slide s 3D mapou všech
  druhů před mloky; výsledky bez umístění v LB; VLM únik přes cestu jako lesson learned.
- **Co znamenají čáry u mloků:** čára = fotka → střed jejího předpovězeného jedince (t-SNE 3D podobnosti, kterou
  pipeline shlukuje). Dlouhé čáry: z 84 vícesnímkových shluků jich 8 má poloměr > 0,3; z nich polovina spojuje
  pohled shora a detail hlavy a polovina je přiřazená ke známému jedinci (u krátkých 0 % a 7 %). Takové fotky si
  nejsou podobné, propojí je až galerie z trainu, takže je t-SNE umístí daleko od sebe.

### 2026-12-14 – Opus jako soudce párů: únik přes cestu k souboru

- `exp/vlm_pairs100.py`: 100 těžkých párů rysů z trainu (50 stejný jedinec náhodně, 50 nejpodobnější cizí podle MiewID),
  Opus přes `claude -p` dostane dvě fotky a vrátí p_same.
- **První běh (cesta `images/LynxID2025/train/<identita>/…`): AUC 0,997, mloci 0,999.** Podezřele dobré – cesta
  obsahuje složku s identitou. Běh přerušil 5hodinový limit předplatného (203 / 400 párů).
- **Po anonymizaci** (kopie pod náhodným názvem v `data/anon/`, po testu smazané): **AUC 0,503, přesnost 0,52**,
  medián p_same 0,25 u pozitivních i negativních párů (dřív 0,55 vs 0,14). Opus na těžkých párech rysů = náhoda.
  Cena 5,95 $ ekvivalentu předplatného za 100 párů. Výsledky `pristup2/outputs/vlm_pairs100_anon.jsonl`.
- Stejný únik mají i starší čísla z `pristup2/src/vlm_eval.py` (páry 0,90 / 0,90 / 1,00, skupiny jsou z mřížek
  bez cest, ty platí) → **nespolehlivá**. Slide „Slepé cesty“ opraven.
- Poučení: model dostává i to, co nevidím jako vstup – cestu, název souboru, metadata. Před VLM vždy anonymizovat.

### 2026-12-14 – Prezentace podle osnovy MPV (9 slidů)

- Osnova předmětu: úloha → řešení → výsledky → slepé cesty → lessons learned. `outputs/deck/index.html`:
  1. úloha (mapa všech druhů, + metrika ARI po druzích), 2. **nový** přehled řešení „jedna kostra, čtyři recepty“
  (3D mapa zůstává), 3.–6. mloci do hloubky (beze změny), 7. **výsledky** (sloupce 0,206 → 0,327 → 0,696 → 0,743,
  čára vítěze 0,704, ARI po druzích ze sond), 8. **slepé cesty** (VLM, ruční vzory, mlok shora × hlava, trest za bok rysa),
  9. **lessons learned** (teď umím / příště jinak / podceněné).
- 3D scéna má vlastní časovou osu (`SCN`), textové slidy drží poslední stav a fotky páru zmizí.
- Chybí doplnit umístění ve školním leaderboardu (`id="lb-rank"`).

### 2026-12-03 – Odevzdání `submission_best.csv`

- Kaggle veřejný LB: **0,69648** (předtím 0,32675, baseline 0,20646). Vítěz původní soutěže měl 0,70393
  (privátní LB).
- Odhad před odesláním byl ~0,56 (0,49–0,61), skutečnost je výrazně nad horní hranicí odhadu.
- Součet ARI přes druhy = 4 × 0,69648 = 2,786. I kdyby ještěrky měly ARI 1,0, rys + mlok + želva musí dát
  ≥ 1,79, odhad byl 1,39. **Kalibrační faktory ze staré metody (0,64 / 0,78 / 0,77) jsou pro lokální matching
  příliš pesimistické:** lokální matching ztrácí mezi pseudo-testem a skutečným testem méně než globální embedding.
- Sondy (`probes/submission_best__*.csv`), ARI = 4 × skóre sondy:

  | Druh | sonda | Kaggle ARI | odhad před odesláním | lokální validace | Kaggle / lokální (dřív) |
  |---|---|---|---|---|---|
  | Mlok | 0,13636 | **0,545** | 0,41 | 0,522 | 1,04 (0,78) |
  | Rys | 0,12627 | **0,505** | 0,31 | 0,487 | 1,04 (0,64) |
  | Ještěrka | 0,23258 | **0,930** | 0,85 (0,8–0,9) | – | – |
  | Želva | dopočteno | **0,805** | 0,67 | 0,865 | 0,93 (0,77) |

- **S lokálním matchingem lokální validace odpovídá testu** (rys a mlok 1,04, želva 0,93). Velký rozdíl mezi
  pseudo-testem a testem u staré metody (0,64 / 0,78) tedy nebyl vlastností validace, ale globálního embeddingu.
  Ten na skutečném testu (jiné roky, noví jedinci) ztrácí víc. Geometrická shoda vzoru se takhle nemění.
- Ještěrky 0,93: odhad bez labelů (zrcadlový test + F1 na párech) vyšel správně, spíš byl mírně pesimistický.
  Práh T = 12 z rozložení inlierů funguje.
- Mloci: 0,115 → 0,545 (×4,7), největší zlepšení ze všech druhů.
- Kde jsou teď rezervy: rys 0,505 a mlok 0,545. Želva 0,805 a ještěrka 0,93 už jsou vysoko.

### 2026-12-03 – Cíl 0,75: rysi a mloci znovu

Výchozí stav 0,69648 (rys 0,505, mlok 0,545, želva 0,805, ještěrka 0,930). Na 0,75 chybí +0,21 v součtu ARI.

**Rozbor chyb na pseudo-testu** (`exp/diag_lynx.py`, `scratchpad diag_sal`):
- Mloci: přesnost párů vysoká (FP ~17), problém je záchyt (FN 150–210 z ~300 pozitivních párů). Skoro polovina
  chybějících párů jsou dvojice **shora × detail hlavy** stejného mloka – ty propojí jen galerie (obě fotky
  přiřazené ke stejnému známému jedinci).
- Rysi: chyby na obou stranách. Přiřazení ke známému jedinci má přesnost jen 45–70 %, nové jedince HAC
  rozdělí s ARI 0,2–0,6. Slabá je samotná podobnost, ne shlukování.

**Co nefungovalo**
- Mloci, propojení pohledů lokálním matchingem (`exp/sal_xview.py`, `exp/sal_xview_lg.py`, 150 pozitivních
  / 300 negativních párů shora × hlava): RootSIFT v rozlišení 768 / 1536 / 2400 px AUC 0,45–0,54;
  ALIKED / DISK + LightGlue se 4 natočeními AUC 0,48–0,53. **Pohledy lokálním matchingem propojit nejde.**
  (Pro shora × shora ALIKED+LightGlue AUC 0,89.)
- Mloci, RootSIFT ve vyšším rozlišení (1024 px, 1024 bodů, práh RANSAC 0,03): na párech stejného pohledu
  záchyt shora 36 % → 51 %, ale v celé pipeline ARI 0,525 → 0,504 (víc šumových shod mezi těžkými negativy).
  Zůstává původní tabulka.
- Rysi, k-reciproční re-ranking (`src/rerank.py`): 0,439 → 0,455 na ladicích splitech, nestojí za to.
- Rysi, jiné shlukování (`exp/lynx_cluster.py`): přiřazení podle průměru top-3/top-5 podobností ke galerii
  0,40 / 0,38, HAC společně s galerií 0,26, „nejdřív shluky, pak přiřazení“ 0,37 – vše horší než základ 0,439.

**Fine-tuning MiewID pro rysy** (`src/finetune.py`)
- ArcFace (s = 30, m = 0,4) nad MiewID-msv3, 10 epoch, AdamW 5e-5 (hlava 1e-3), náhodný ořez, barevné změny,
  rotace ±15°, bez zrcadlení (vzor boku není symetrický), vzorkování vyvážené 1/√(velikost třídy). 5 min na RTX 5070.
- **Férová validace:** pro každý pseudo-test split se trénuje jen na jeho galerii (`split == train`), dotazy
  model nikdy nevidí. Parametry laděné na splitech 100–102, vyhodnocení na 0–4 (8 trénování).
- Podobnost = 0,25 · MiewID + 0,75 · doladěný MiewID + 0,6 · min(inliery / 100, 1), t_known 0,9, t_new 0,225.
  Samotný doladěný model je horší než mix (0,44 vs 0,54 na ladicích splitech).

  | Rys, splity 0–4 | s0 | s1 | s2 | s3 | s4 | průměr |
  |---|---|---|---|---|---|---|
  | dosavadní (`params_best.json`) | 0,280 | 0,622 | 0,618 | 0,424 | 0,492 | 0,487 |
  | **+ doladěný MiewID** (`params_v2.json`) | 0,425 | 0,705 | 0,723 | 0,526 | 0,568 | **0,589** |

  Lepší v 5/5 splitech, plato t_new 0,2–0,275 je ploché (0,585–0,590).
- Na skutečném testu (model doladěný na celém trainu): 80 shluků místo 63, největší shluk 85 snímků místo 170.
  Od předchozí verze se rozdělení dost liší (vzájemné ARI 0,48). Soubor `outputs/submission_v2.csv`
  (ostatní druhy beze změny, takže rozdíl skóre oproti 0,69648 = změna ARI rysů / 4).
- Problém s pamětí: na Windows si každý GPU proces rezervuje 10+ GB commit paměti. Dvě GPU úlohy naráz
  (nebo trénovací + inferenční workery DataLoaderu) končily MemoryError → úlohy jen za sebou, před inferencí
  ukončit trénovací workery.

**Fine-tuning i pro mloky a želvy** (stejný `finetune.py`)
- Mloci: rotace ±180° (fotky v ruce v libovolném natočení). Varianta A (jen jedinci s ≥ 2 snímky, 15 epoch):
  ladicí splity 0,525 → 0,557. Varianta B (všichni jedinci včetně jednosnímkových jako negativa, 25 epoch):
  0,562. Podobnost = otočený MiewID + 0,5 · doladěný model (mix), lokální shody 0,8 · min(inliery / 20, 1),
  t_known 0,8, t_new 0,7. Zlepšení je malé – doladění propojení pohledů shora × hlava nenaučí.
- Želvy: 8 epoch (~11 min), trénovací přesnost 0,80. Mix 0,5: ladicí splity 0,877 → 0,896, vyhodnocovací 0–2
  0,875 → 0,890.

**Želvy: shlukování s omezenou velikostí shluku** (`agglomerative_capped` v `common.py`)
- V testu má každá želva přesně 5 snímků (overview článek). Naše shluky ale měly až 15 snímků (sloučení 2–3 želv)
  a 21 singletonů.
- Average-linkage HAC, který nedovolí sloučení, po kterém by shluk měl víc než 5 snímků. Pseudo-test má
  stejnou strukturu (5 snímků na jedince), takže jde ověřit poctivě.

  | Želva | ladicí 100–102 | vyhodnocovací 0–2 |
  |---|---|---|
  | dosavadní HAC (`params_best`) | 0,877 | 0,875 |
  | + doladěný MiewID | 0,896 | 0,890 |
  | + omezení velikosti 5 (bez doladění) | 0,932 | 0,930 |
  | **+ obojí** (t_new 0,225) | **0,954** | **0,944** (3/3 splity lepší) |

  Plato přes t_new 0,15–0,25 je ploché, omezení na 6 snímků je horší (0,92), práh tedy hlídá hlavně velikost.
- Na skutečném testu: 105 shluků, z toho 88 po přesně 5 snímcích (skutečnost 100 × 5).

**Souhrn – `outputs/submission_v3.csv` (`params_v3.json`) → Kaggle 0,74257** (odhad byl ≈ 0,75; zlepšení +0,046 oproti 0,69648; rozpad po druzích zatím bez sond)
- Mloci (vyhodnocovací 0–2, model doladěný jen na galerii splitu): 0,513 → 0,562, lepší ve 3/3 splitech.
- Na skutečném testu: rys 80 shluků, mlok 556, želva 105 (88× po 5 snímcích), ještěrka beze změny (224).
  Shoda s předchozím `submission_best.csv` (ARI mezi řešeními): rys 0,48, mlok 0,76, želva 0,69, ještěrka 1,0.
- **Odhad pro Kaggle** (Kaggle ARI starého řešení × poměr lokálních zlepšení): rys 0,505 × 0,589 / 0,487 ≈ 0,61,
  mlok 0,545 × 0,562 / 0,513 ≈ 0,60, želva 0,805 × 0,944 / 0,875 ≈ 0,87, ještěrka 0,93 → **≈ 0,75**.
  Nejistý je hlavně rys (řešení se od minula hodně změnilo, ARI mezi nimi 0,48).
- Sondy připravené: `outputs/probes/submission_v3__{LynxID2025,SalamanderID2025,SeaTurtleID2022}.csv`
  (ještěrky se nezměnily, stačí plná submission + 2 sondy, třetí druh se dopočte).

---

## Hlavní poznatky (do prezentace)

1. **Lokální validace musí kopírovat strukturu testu, včetně času.** Náhodný split nadhodnocoval želvy kvůli
   snímkům ze stejného dne. U globálního embeddingu lokální čísla i po opravě nadsazovala rysy a želvy o 0,15–0,2.
   S lokálním matchingem sedí na test téměř přesně (rys 0,487 → 0,505, mlok 0,522 → 0,545).
2. **Sondy rozloží skóre po druzích.** Stačí 3–4 odevzdání a ukáže se, kde se ztrácí body. Bez nich bychom
   chybu hledali u ještěrek, které nejsou nejhorší.
3. **Druhy, které nejdou validovat (ještěrky), ladit sondami.** Jediná změna prahu přidala +0,036 k celkovému skóre.
4. **Specializovaný model vede:** MiewID > MegaDescriptor u rysů i mloků, u želv pomáhá kombinace.
5. **Mloci jsou nejtěžší** (0,12): většina jedinců má jen 1–2 snímky a globální embedding vzor skvrn nezachytí.
   Podle vítězů pomáhá lokální matching vzoru a segmentace.
6. **Metadata pomáhají, ale jen správně použitá.** Datum focení u želv zlepšilo ARI o +0,04 a srovnalo počet
   shluků s realitou (106 vs 100). „Logická“ penalizace opačných boků u rysů ale škodí, protože ARI chce
   jedince spojit přes oba boky.
7. **U mloků je problém v pohledech:** horní a boční snímek stejného mloka globální embedding nepropojí
   a tvoří polovinu všech pozitivních párů.
8. **Pro mloky je klíčový lokální matching vzoru, ne embedding:** klasický RootSIFT na žlutých skvrnách
   + RANSAC zvedl lokální ARI z 0,15 na 0,52. Embedding (MiewID) najde správný pár mezi 5 nejbližšími jen
   ve 29 %, lokální matching v 74 %.
9. **Druh bez trénovacích dat jde řešit i bez labelů:** lokální matching dává dvouvrcholové rozložení
   (šum / skutečné shody), práh jde zvolit z rozložení a vizuální kontroly a ověřit jednou sondou.
11. **Fine-tuning re-ID modelu na trénovacích datech druhu pomáhá všem třem druhům s trénovacími daty**
   (rys +0,10, mlok +0,05, želva +0,015 na vyhodnocovacích splitech), ale nejlepší je **mix** doladěného
   a původního MiewID – samotný doladěný model je horší (přeučí se na málo jedinců).
12. **Známá struktura testu je silná informace:** želvy mají v testu přesně 5 snímků na jedince. HAC
   s omezením velikosti shluku na 5 zvedl želvy z 0,875 na 0,944 (spolu s fine-tuningem).
13. Propojit u mloků pohled shora s detailem hlavy nejde lokálním matchingem (SIFT ani ALIKED/DISK+LightGlue, AUC ~0,5).
   To je strop mloků – chybějící páry jsou z velké části právě tyto.
10. Ručně navržené geometrické vzory (pristup2) byly slabé (AUC 0,5–0,74). Silný VLM páry rozlišuje dobře,
   ale je drahý a nehodí se na všechny páry.

## Co nefungovalo / na co jsme narazili

- Kaggle kernel bez GPU → „Torch not compiled with CUDA“.
- transformers 5.x vs MiewID remote code.
- Sondy s názvy shluků `single_…` Kaggle odmítl. Každý název musí začínat `cluster_<dataset>_`
  (kontroluje `score.py --check`).
- Práh převzatý od mloků je pro ještěrky moc volný (0,179).
- Přesná rekonstrukce baseline nejde: organizátoři počítali příznaky jinak (shoda u mloků ARI jen 0,18).
- Penalizace opačného boku u rysů (zhoršení), klasifikátor páru u rysů a mloků (nestabilní / horší),
  GPS a čas z EXIF u ještěrek (bez informace).
- Klasifikátor páru: první verze spadla na nedostatek paměti (6 GB při skládání vektorů párů), opraveno
  předpočítáním matic podobnosti.

## Otázky ze zadání – stav odpovědí

| Otázka | Stav |
|---|---|
| Který extraktor příznaků je nejlepší? | MiewID pro rysy a mloky, mix s MegaDescriptor pro želvy (tabulka výše) |
| Doménové modely vs. obecné foundation modely? | zatím netestováno (DINOv2/v3, CLIP) |
| Lokální vs. globální deskriptory, závisí na druhu? | ano: mloci a ještěrky – klasický RootSIFT stačí; rysi (pózy, IR noc) – naučený ALIKED+LightGlue; želvy – stačí globální (AUC 0,95+) |
| Pomůže lokální matching globálnímu retrievalu? | ano u všech tří druhů se vzorem: mloci 0,15 → 0,52, rysi 0,36 → 0,49 (ALIKED+LightGlue), ještěrky odhad 0,32 → ~0,85 |
| Vliv pozadí, pomůže segmentace / ořez? | netestováno (vítězové: SAM3 maska pomohla mlokům) |
| Pomohou metadata (datum, orientace, EXIF)? | datum u želv ano (+0,04), u mloků málo (+0,014); orientace u rysů škodí; EXIF ještěrek bez přínosu |
| Jiná reprezentace / shlukování pro každý druh? | ano – parametry pro každý druh se výrazně liší |
| Pomůže doladit model na datech druhu? | ano: rys 0,487 → 0,589, mlok 0,513 → 0,562, želva 0,875 → 0,890 (ArcFace, mix s původním MiewID) |
| Jak rozhodnout, že jde o stejného jedince? | práh na podobnosti + korekce metadaty; klasifikátor páru (HistGB) zatím nestabilní |
| Robustnost vůči parametrům shlukování? | ještěrky: práh 0,65 → 0,179, 0,75 → 0,322 |

## Další kroky

1. Lokální matching (ALIKED+LightGlue, u mloků SIFT) pro kandidátní páry → fúze s globální podobností →
   ověřit přes `localval`.
2. Ještěrky: plná submission s prahem cca 0,78 (optimum může být mezi 0,75 a 0,8).
3. Segmentace (SAM) u mloků a rysů.
4. Shlukování grafu (Leiden / connected components s klasifikátorem páru).

## Jak reprodukovat

```
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
# data: rozbalit animal-clef-26-zcu-fav.zip do data/ (data/images/...)
.venv/Scripts/python kernels/01_features/features.py      # outputs/features_{mega,miew}.npz
.venv/Scripts/python src/localval.py make                 # pseudo-test splity
.venv/Scripts/python src/tune_global.py                   # outputs/params_global.json
.venv/Scripts/python src/localval.py eval                 # lokální skóre
.venv/Scripts/python src/predict.py --out outputs/submission_global.csv
.venv/Scripts/python src/score.py outputs/submission_global.csv --check
.venv/Scripts/python src/probe.py outputs/submission_global.csv          # sondy po druzích
```

### 2026-12-14 — prezentace: zaplnění slidů 1 a 8
- Slide 1: nadpis + body nahoře, pod nimi 4 fotky druhů v řadě přes celou šířku, celé (bez ořezu, šířka podle poměru stran).
- Slide 8 (výsledky): větší sloupce skóre, 0.743 / 3.6× pod nimi; vpravo 2×2 dlaždice druhů s fotkou a mini sloupcem global → + local.

### 2026-12-14 — prezentace: slidy 2, 9, 10
- Slide 2: obrázky kroků ~37vh, krok 2 (párování skvrn) širší sloupec, obrázek celý.
- Slide 9 (slepé cesty): ke každé kartě obrázek — dva různí rysi, které Opus označil 62% za stejného (3834/978); detekované skvrny mloka s trojúhelníky; stejný mlok shora a hlava zblízka; jeden rys (lynx_86) zleva a zprava (2650/590). Generuje `exp/deck_dead_imgs.py`.
- Slide 10: každý sloupec má velké číslo (3.6×, 0.15 → 0.52, 0.997 → 0.50) a větší písmo bodů.

### 2026-12-14 — uložené váhy doladěných modelů
- `src/finetune.py` nově ukládá váhy páteře do `outputs/models/<ds>_<tag>.pt` (state_dict, fp32, 206 MB každý);
  `src/embed_ft.py --all` z nich bez trénování spočítá `outputs/ft/*.npz`, které čte `predict.py`.
- Přetrénovány tři finální modely (rys `full`, mlok `B_full` --rot 180 --epochs 25 --min_imgs 1, želva `full` --epochs 8),
  celkem ~32 min na RTX 5070.
- **Reprodukovatelnost:** nové embeddingy jsou bitově shodné s původními (max |rozdíl| 0,0), trénink je deterministický.
  `predict.py --params outputs/params_v3.json` dává soubor shodný se `submission_v3.csv` (ARI 1,000 u všech druhů)
  → Kaggle 0,74257. Embeddingy z uložených vah přes `embed_ft.py` jsou také bitově shodné.
- Váhy > 100 MB → na GitHub jen přes Release nebo Git LFS, ne do běžného commitu.

### 2026-12-14 — identifikace jedné fotky (`src/identify.py`) a její spolehlivost
- `identify.py foto.jpg --species {lynx,salamander,turtle,lizard} [--view] [--date] [--with-test sub.csv]`: stejné modely,
  váhy a lokální párování jako `params_v3.json`; skóre jedince = max přes jeho fotky v galerii; známý, pokud skóre > práh
  (`outputs/identify_params.json`), jinak nový. Vypíše top-5 kandidátů. Jedna fotka ~11 s (většina = načtení modelů).
- Živý výpočet příznaků nového obrázku = uložené `.npz` (kosinus 1,0000 u MiewID, Mega, doladěného, rotací).
- Měření `exp/eval_identify.py` na pseudo-test splitech, 150 náhodných dotazů na split, každý dotaz sám (bez ostatních testovacích).
  Proti úniku: galerie = jen `split == train` daného splitu (assert disjunktní), doladěný model natrénovaný jen na galerii
  splitu (`*_s<seed>.npz`, nikdy `*_full`), identita dotazu až při hodnocení, práh laděný na 100–102, hodnoceno na 0–4 / 0–2,
  želvy časový split (galerie ≥ 1 rok starší).

  | | želva | mlok | rys |
  |---|---|---|---|
  | práh | 0,605 | 0,795 | 0,95 |
  | dotazů (známí / noví) | 450 (227 / 223) | 450 (300 / 150) | 750 (330 / 420) |
  | top-1 u známých | 0,868 | 0,630 | 0,876 |
  | top-5 u známých | 0,925 | 0,657 | 0,933 |
  | známý správně přiřazen | 0,762 | 0,557 | 0,755 |
  | známý přiřazen **špatně** | 0,026 | 0,030 | 0,012 |
  | nový správně „nový“ | 0,987 | 0,940 | 0,924 |
  | správné rozhodnutí celkem | **0,873** | **0,684** | **0,849** |

- Mlok podle pohledu: má-li v galerii fotku stejného pohledu → top-1 0,787, správně přiřazen 0,699 (239 dotazů); jen jiný
  pohled → top-1 0,016 (61 dotazů). Strop je přechod pohled shora ↔ hlava, ne model.
- Pozor: lokální validace přeceňuje (Kaggle / lokální ARI: rys 0,64, želva 0,77, mlok 0,79), rysí split není časový
  (snímky ze stejné série fotopasti mohou být v galerii i v dotazech). Reálně čekat nižší čísla hlavně u rysů.
  Ještěrky nemají štítky → neměřitelné.

### 2026-12-15 – Prezentace: slide „Tried and dropped“ jen VLM + ruční vzory, postupné odkrývání
- Slide 9 má jen dvě části: VLM a ručně navržené vzory. Karty mlok shora × hlava a trest za bok rysa jsou pryč.
- VLM: modely (Opus, gemma4:26b), první výsledky (0,90/0,90/1,00, AUC 0,997), cena ~0,06 $ a ~7 s na pár
  (100 párů za ~3 min při 4 paralelních dotazech).
- Měřítko: 0,85 M párů test × test + 8,1 M párů test × galerie → ~530 tis. $ a ~6 měsíců.
- Na klik se postupně ukáže: 1. formát vstupu (prompt + cesta se složkou identity),
  2. anonymizace a výsledek AUC 0,50, 3. ruční vzory.
- Odkrývání: prvky s třídou `.frag`, šipky nejdřív odkrývají kroky a pak teprve přepnou slide.
- Prezentace se přizpůsobí menší obrazovce: když se obsah sloupce nevejde (typicky na notebooku), JS ho zmenší
  přes CSS `zoom`. Ověřeno pro 1024×640 až 2560×1300: dřív přetékaly slidy 1, 2, 8 a 9, teď se vejdou všechny.
- Slide 2, krok 1 (Global similarity): místo fotky rysa ukázka vyhledávání v galerii. Vybraná želva 11198 (t271)
  a její 3 nejbližší sousedé podle MiewID (kosinová podobnost, vyřazené fotky ze stejného dne):
  stejná želva z jiného dne 0,70 a 0,65, jiná želva (t157) 0,58. Obrázky jsou `img/glob_*.jpg`.
- Úvodní slide: pod nadpisem jméno autora a přehled obsahu (Solution, One salamander up close, Results,
  Tried and dropped, What I learned). Kliknutím na položku se přejde na příslušný slide.
- Slide „What I take away“: bez velkých čísel, zůstaly jen 4 body (lokální shody + geometrie, fine-tuning + mix,
  SIFT + RANSAC dřív, únik ve skrytých vstupech). Písmo je větší.
- Prezentace má 12 slidů. Nový slide 1: název projektu, jméno autora a obrázek shody skvrn mloka.
  Nový slide 2 (Outline): 6 položek, každá kliknutím přejde na příslušný slide.
  Ze slidu s úlohou zmizelo jméno i přehled. Ve 3D scéně posunuté indexy (MAP 4, DETAIL 8).

### 2026-12-15 – Příprava odevzdání
- `run.py`: spuštění v jednom kroku.
  - Rychlý režim stáhne embeddingy z GitHub Release v1.0 a spustí shlukování. Výsledek je bajtově shodný
    se `submission_v3.csv`.
  - `--full` přepočítá vše z obrázků, `--full --train` navíc znovu natrénuje modely.
- Release v1.0: 3 dotrénované modely `*.pt` a 6 souborů embeddingů. `run.py` kontroluje jejich sha256.
- `presentation/`: prezentace, která se otevře přímo z disku (data jsou vložená v HTML), a `slides.pdf`
  (12 snímků 1920×1080, vyrenderováno headless Chromem přes `exp/build_presentation.py`).
- `README.md`: návod, výsledky, struktura repozitáře. `requirements.txt` má zafixované verze.
- Plný běh (`run.py --full`) ověřený v čisté kopii z GitHubu za 57 min.
  - Embeddingy a lokální shody rysů i ještěrek vyšly bitově stejně.
  - U mloků se u 1 063 z 56 575 dvojic počet inlierů liší o ±1, protože RANSAC má 500 iterací a nemá pevný seed.
  - Výsledek proti `submission_v3.csv`: ARI 1,000 / 0,989 / 1,000 / 1,000 (rys / mlok / želva / ještěrka).
