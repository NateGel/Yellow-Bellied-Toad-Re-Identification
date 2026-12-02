# Benchmark-Vergleich: MegaDescriptor-L-384 (Reviewer 2, Major Comment 3)

**Ziel:** Prüfen, ob der Vorteil der binären Bauchmuster-Masken gegenüber RGB auch
bei einem anderen, speziell für Animal Re-ID vortrainierten Feature-Extractor
besteht. Das Modell wird **frozen / out-of-the-box** verwendet: kein Training,
kein Fine-Tuning, kein ArcFace. Es werden nur Embeddings extrahiert und mit
unserer bestehenden Retrieval-Pipeline ausgewertet.

---

## 1. Ergebnisse

Alle Werte in Prozent. DINOv2-Zeilen wie im Paper bzw. in der Aufgabenstellung;
MegaDescriptor-Zeilen neu.

### Validation (2023)

| Modell                  | Rank-1 | Rank-5 | Rank-10 | mAP  | EER  |
|-------------------------|-------:|-------:|--------:|-----:|-----:|
| DINOv2 + ArcFace, RGB   | 77.6   | 84.7   | 87.1    | 87.1 | 20.0 |
| DINOv2 + ArcFace, Mask  | 95.3   | 97.3   | 98.4    | 96.8 | 5.2  |
| MegaDescriptor, RGB     | 36.5   | 53.7   | 61.2    | 65.9 | 38.6 |
| MegaDescriptor, Mask    | 55.3   | 72.5   | 79.2    | 72.0 | 36.3 |

### Test (2024)

| Modell                  | Rank-1 | Rank-5 | Rank-10 | mAP  | EER  |
|-------------------------|-------:|-------:|--------:|-----:|-----:|
| DINOv2 + ArcFace, RGB   | 60.1   | 68.6   | 72.3    | 82.6 | 23.8 |
| DINOv2 + ArcFace, Mask  | 82.4   | 89.9   | 91.5    | 92.5 | 11.6 |
| MegaDescriptor, RGB     | 27.7   | 38.8   | 48.9    | 61.4 | 33.5 |
| MegaDescriptor, Mask    | 47.9   | 62.8   | 66.0    | 75.2 | 33.4 |

Query-Set (identisch für alle Zeilen, über `element_id` abgeglichen):

| Split | Galerie | Queries | bekannt (Rank/mAP) | neu |
|-------|--------:|--------:|-------------------:|----:|
| Val 2023  | 2 368 (Train 2019–2022) | 369 | 255 | 114 |
| Test 2024 | 2 368 (Train 2019–2022) | 544 | 188 | 356 |

---

## 2. Einschätzung

**Mask vs. RGB beim MegaDescriptor:** Die Masken sind auch hier deutlich besser.

| Δ (Mask − RGB)  | Rank-1 | Rank-5 | Rank-10 | mAP   | EER  |
|-----------------|-------:|-------:|--------:|------:|-----:|
| Validation 2023 | +18.8  | +18.8  | +18.0   | +6.1  | −2.3 |
| Test 2024       | +20.2  | +24.0  | +17.1   | +13.8 | −0.1 |

- Der Vorteil der binären Bauchmuster-Repräsentation zeigt sich also auch bei
  einem unabhängigen, nicht auf unseren Daten trainierten Feature-Extractor.
  Er ist kein Artefakt unseres DINOv2-/ArcFace-Trainings.
- **Open-Set (EER):** Die Maske hilft hier kaum (Val −2.3, Test −0.1 Pp.). Ohne
  Anpassung an die Daten trennen die Ähnlichkeitswerte des MegaDescriptor
  bekannte und neue Individuen schlecht (EER ≈ 33–39 %), unabhängig von der
  Repräsentation.

**Vergleich mit DINOv2 + ArcFace:** Das auf dem Unken-Datensatz fine-getunte
Modell ist in allen Metriken klar besser (Test Rank-1 Mask: 82.4 vs. 47.9;
RGB: 60.1 vs. 27.7). Das ist erwartbar: Es handelt sich nicht um einen
kontrollierten Architekturvergleich, sondern um einen Vergleich mit einem
unverändert übertragenen Animal-Re-ID-Modell. Für die Fragestellung des Papers
(Repräsentation der Daten, nicht Modellwahl) ist entscheidend, dass die
Rangfolge **Mask > RGB** bei beiden Feature-Extractoren gleich ist.

---

## 3. Modellkonfiguration und Preprocessing (Reproduzierbarkeit)

| Punkt | Wert |
|---|---|
| Modell | MegaDescriptor-L-384, Hugging Face `BVRA/MegaDescriptor-L-384` |
| Modellrevision | `33b3c6f4ee0c386a4126cc3dcd23843920613fa1` |
| Architektur | Swin-L (`swin_large_patch4_window12_384`), 228.8 M Parameter |
| Laden | `timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True, num_classes=0)` |
| Gewichte | frozen: `eval()`, `torch.no_grad()`, `requires_grad=False`; kein Training |
| Embedding | 1536-d (gepoolte Features), L2-normalisiert |
| Input-Auflösung | `Resize((384, 384))` (torchvision, bilinear) |
| Normalisierung | `Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))` (laut Modellkarte) |
| RGB-Input | normalisierte RGB-Bauchaufnahmen (`extracted/color_patterns/`, 112×300) |
| Mask-Input | binäre Bauchmuster-Masken (`extracted/patterns/`, 112×300), in 3 identische Kanäle kopiert |
| Augmentierung / TTA | keine |
| Ähnlichkeit | Cosine Similarity (faiss `IndexFlatIP` auf L2-normalisierten Embeddings) |
| Closed-Set | Rank-1/5/10, mAP nur über bekannte Queries |
| Open-Set | Score = max. Cosine Similarity zur Galerie; EER aus FAR/FRR über Schwellenwert-Sweep (50 Stufen), kein Deployment-Schwellenwert |
| Software | Python 3.14.4, PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.26, huggingface_hub 1.11.0, faiss 1.13.2, NumPy 2.4.4 |
| Hardware | Apple M1 (MPS), Laufzeit ca. 30 min für alle 6 562 Bilder |

Die DINOv2-Transformationen (Letterbox auf 518 px, ImageNet-Normalisierung) wurden
**nicht** übernommen. RGB und Masken durchlaufen exakt dieselbe Vorverarbeitung
und dasselbe Modell.

### Technische Besonderheiten

1. **Widersprüchliche Normalisierung in den offiziellen Quellen.** Die Modellkarte
   nennt mean = std = 0.5. Das WildlifeTools-Inference-Tutorial und die
   timm-`config.json` des Modells nennen ImageNet-Werte. Wir folgen der
   Modellkarte. Die Entscheidung wurde vor der Auswertung getroffen; es wurde
   nichts anhand der Ergebnisse optimiert.
2. **Seitenverhältnis.** Das dokumentierte `Resize((384, 384))` streckt die
   112×300-Crops auf ein Quadrat. Das ist die offizielle Vorverarbeitung und
   gilt identisch für RGB und Masken; es wurden keine weiteren geometrischen
   Transformationen eingeführt.
3. **Masken nach Resize.** Durch die bilineare Interpolation entstehen an den
   Musterkanten Grauwerte; die Masken sind nach dem Resize also nicht mehr
   streng binär. Gilt für alle Masken gleich.
4. **mAP-Definition.** Wie in der bestehenden Pipeline wird mAP über die
   Top-10-Treffer berechnet; Queries ohne korrekten Treffer in den Top-10 gehen
   nicht in den Mittelwert ein. Deshalb kann mAP über Rank-10 liegen
   (z. B. Test-Mask 75.2 vs. 66.0). Gleiche Definition wie im Paper.
5. **Lizenz.** Die MegaDescriptor-Gewichte stehen unter CC-BY-NC-4.0
   (nicht-kommerziell).
6. **Abweichung bei der DINOv2-RGB-Referenz.** Die lokal vorhandenen
   No-TTA-Embeddings von `models/best_model.pt` ergeben Val/Test Rank-1 =
   86.7 / 70.2 statt 77.6 / 60.1 wie im Paper (Server-Lauf). Die Mask-Referenz
   stimmt exakt. Die MegaDescriptor-Zeilen sind davon nicht betroffen; die
   Herkunft der Paper-RGB-Werte sollte aber noch geprüft werden.

---

## 4. Textvorschlag für das Paper (Methoden)

> As an additional reference, we evaluated the pretrained animal
> re-identification model MegaDescriptor-L-384 (Čermák et al., 2024; Swin-L,
> Hugging Face `BVRA/MegaDescriptor-L-384`, revision `33b3c6f`) without any
> training or fine-tuning. Following the model card, images were resized to
> 384×384 pixels and normalized with mean and standard deviation of 0.5 per
> channel; binary masks were replicated to three channels. The resulting
> 1536-dimensional embeddings were L2-normalized and compared by cosine
> similarity, using the same gallery, temporal splits, query set, metrics and
> open-set protocol as for our models, without test-time augmentation
> (timm 1.0.26, PyTorch 2.11.0).

Referenz: Čermák, V., Picek, L., Adam, L., Papafitsoros, K. (2024).
*WildlifeDatasets: An Open-Source Toolkit for Animal Re-Identification.* WACV 2024.

---

## 5. Ausführen

```bash
bash scripts/run_megadescriptor.sh
# Fallback bei technischen Problemen (wurde nicht benötigt):
MODEL=BVRA/MegaDescriptor-B-224 IMG_SIZE=224 bash scripts/run_megadescriptor.sh
# nur Auswertung, wenn Embeddings schon existieren:
python -m scripts.eval_megadescriptor --skip-extract
```

Code: `scripts/eval_megadescriptor.py` (nutzt `compare_models.load_all` und
`fuse_eval.retrieval_metrics`, also dieselben Metrik-Funktionen wie das Paper).
Ausgaben: `embeddings/comparison_megadescriptor_l384_{val,test}.csv`,
`embeddings/megadescriptor_l384_config.json`.

---

## 6. Erweiterung: MegaDescriptor fine-getunt (gleiches Rezept wie DINOv2 + ArcFace)

Damit der Vergleich nicht nur „frozen vs. fine-getunt“ ist, wird der
MegaDescriptor-L-384 zusätzlich mit **exakt demselben Trainingsrezept** wie
DINOv2-B fine-getunt (RGB und Maske getrennt):

| Punkt | DINOv2-B + ArcFace | MegaDescriptor-L + ArcFace |
|---|---|---|
| Head | Linear→BN→ReLU→Linear→BN, 512-d, L2 | identisch |
| Loss | ArcFace m = 0.5, s = 64 | identisch |
| Sampling | PK, K = 4, Batch 64 | identisch |
| Schedule | 5 Warm-up (Backbone frozen) + 40 Fine-Tune, Cosine | identisch |
| Optimizer | AdamW 3e-4, Backbone-LR ×0.1, wd 1e-4 | identisch |
| Entfrostet | letzte 6 von 12 ViT-Blöcken + Norm (≈ 43 M Param.) | letzte 6 von 24 Swin-Blöcken + Stage-4-PatchMerging + Norm (≈ 90 M Param.) |
| Augmentierung | Flip, Affine (±5°, 2 %, 0.95–1.05), ColorJitter 0.15 | identisch |
| Checkpoint | bestes Val-Rank-1 | identisch |
| Input | Letterbox 518², ImageNet-Norm | `Resize((384,384))`, Norm 0.5 (wie frozen-Benchmark / Modellkarte) |
| Stochastic Depth | 0 (timm-Default DINOv2) | auf 0 gesetzt (timm-Default Swin: 0.1–0.2) |

Ausführen (ein Lauf): `bash scripts/run_megadescriptor_ft.sh` → Zeilen
„MegaDescriptor+ArcFace RGB/Mask“ in
`embeddings/comparison_megadescriptor_l384_{val,test}.csv`.

### Ergebnisse (3 Seeds + Bootstrap, Lauf vom 1./2.12.2026)

Hinweis: Fine-Tuning war in der ursprünglichen Aufgabenstellung **nicht** vorgesehen; dies ist ein
zusätzliches Kontrollexperiment. Die frozen-Zeilen oben bleiben die eigentliche Antwort auf Reviewer 2.

Alle trainierten Modelle (DINOv2-B und MegaDescriptor, je RGB/Maske) wurden mit Seeds 0, 1, 2 trainiert
(`scripts/run_seeds.sh`). Werte in %: Mittelwert ± SD über Seeds [95-%-Bootstrap-KI]. Bootstrap: 2 000
Ziehungen der Queries nach Individuum, geschichtet nach bekannt/neu, Galerie fest, gepaart über alle Modelle
(`scripts/bootstrap_eval.py`). „(orig)“ = ursprüngliche, ungeseedete Checkpoints.

Berichtet ist der **zweite Durchlauf** (der erste vom 26./27.11. ging mit dem lokalen Ordner verloren).
Gegenüber dem ersten Durchlauf: MegaDescriptor + ArcFace identisch, DINOv2-B-Mittelwerte max. 2.1 Pp.
anders (nicht deterministische GPU-Kernels), keine Signifikanzaussage geändert. Die Paper-Tabellen
(`results/paper_tables.{md,tex}`) und Abbildungen (`figures/`) stammen aus genau diesen Zahlen.

#### Test (2024)

| Modell | Seeds | R1 | R5 | R10 | mAP | EER |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2+ArcFace RGB | 3 | 65.8 ± 1.3 [58.1, 73.2] | 77.0 ± 2.1 [69.8, 83.6] | 79.6 ± 2.6 [72.6, 86.0] | 83.1 ± 0.8 [79.3, 86.6] | 25.5 ± 1.2 [21.7, 29.4] |
| DINOv2+ArcFace Mask | 3 | 84.2 ± 0.8 [77.8, 89.8] | 91.7 ± 0.3 [86.9, 95.5] | 92.9 ± 1.1 [88.4, 96.4] | 92.5 ± 1.5 [88.8, 95.4] | 14.0 ± 1.7 [10.1, 17.8] |
| MegaDescriptor RGB | 1 | 27.7 [19.8, 35.7] | 38.8 [29.3, 48.1] | 48.9 [40.1, 58.0] | 61.4 [53.4, 69.2] | 33.5 [28.9, 38.3] |
| MegaDescriptor Mask | 1 | 47.9 [38.7, 56.3] | 62.8 [53.9, 71.0] | 66.0 [57.5, 74.1] | 75.2 [69.2, 80.4] | 33.4 [29.3, 38.5] |
| MegaDescriptor+ArcFace RGB | 3 | 47.0 ± 1.7 [38.4, 55.1] | 59.2 ± 1.1 [50.5, 67.2] | 63.5 ± 1.6 [55.6, 71.2] | 74.2 ± 0.4 [69.5, 78.4] | 30.3 ± 1.4 [26.4, 34.1] |
| MegaDescriptor+ArcFace Mask | 3 | 65.2 ± 1.3 [57.4, 72.8] | 74.1 ± 2.1 [66.5, 81.5] | 77.5 ± 2.6 [70.1, 84.5] | 84.4 ± 1.5 [80.6, 87.9] | 27.2 ± 1.5 [22.5, 31.8] |
| DINOv2+ArcFace RGB (orig) | 1 | 70.2 [62.1, 78.1] | 81.4 [74.0, 88.0] | 84.0 [77.3, 89.9] | 84.3 [79.3, 88.6] | 22.8 [17.9, 27.7] |
| DINOv2+ArcFace Mask (orig) | 1 | 82.4 [75.3, 88.8] | 89.9 [84.7, 94.2] | 91.5 [86.3, 95.8] | 92.5 [88.6, 95.9] | 11.6 [7.1, 15.1] |

Gepaarte Differenzen Test (2024) (Pp., **fett** = 95-%-KI schließt 0 aus):

| A − B | R1 | R5 | R10 | mAP | EER |
|---|---:|---:|---:|---:|---:|
| DINOv2+ArcFace Mask − DINOv2+ArcFace RGB | **+18.4 [+13.1, +24.2]** | **+14.7 [+8.9, +21.1]** | **+13.3 [+7.6, +19.4]** | **+9.4 [+5.0, +13.5]** | **-11.5 [-15.5, -7.9]** |
| MegaDescriptor Mask − MegaDescriptor RGB | **+20.2 [+9.9, +29.9]** | **+23.9 [+15.9, +31.7]** | **+17.0 [+9.0, +25.1]** | **+13.9 [+3.7, +23.3]** | -0.1 [-5.7, +6.4] |
| MegaDescriptor+ArcFace Mask − MegaDescriptor+ArcFace RGB | **+18.3 [+11.2, +25.0]** | **+14.9 [+9.4, +20.6]** | **+14.0 [+8.9, +19.4]** | **+10.2 [+5.8, +14.6]** | -3.1 [-8.2, +1.8] |
| MegaDescriptor+ArcFace RGB − MegaDescriptor RGB | **+19.3 [+13.6, +25.1]** | **+20.4 [+13.6, +27.2]** | **+14.5 [+9.2, +19.9]** | **+12.8 [+5.1, +20.5]** | -3.1 [-8.4, +1.8] |
| MegaDescriptor+ArcFace Mask − MegaDescriptor Mask | **+17.4 [+11.2, +23.9]** | **+11.3 [+5.8, +17.1]** | **+11.5 [+6.4, +17.2]** | **+9.1 [+4.1, +14.3]** | **-6.2 [-11.8, -1.7]** |
| MegaDescriptor+ArcFace RGB − DINOv2+ArcFace RGB | **-18.8 [-24.3, -13.3]** | **-17.7 [-22.9, -12.8]** | **-16.1 [-21.0, -11.6]** | **-8.9 [-13.1, -4.9]** | **+4.8 [+0.5, +8.7]** |
| MegaDescriptor+ArcFace Mask − DINOv2+ArcFace Mask | **-19.0 [-24.2, -14.0]** | **-17.6 [-23.8, -11.7]** | **-15.4 [-21.5, -9.9]** | **-8.1 [-12.2, -3.9]** | **+13.2 [+9.7, +16.8]** |

#### Validation (2023)

| Modell | Seeds | R1 | R5 | R10 | mAP | EER |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2+ArcFace RGB | 3 | 84.1 ± 0.2 [79.4, 88.3] | 90.1 ± 1.5 [86.1, 93.5] | 91.2 ± 0.8 [87.4, 94.4] | 90.0 ± 0.4 [88.0, 92.0] | 19.3 ± 1.8 [15.5, 22.6] |
| DINOv2+ArcFace Mask | 3 | 94.5 ± 0.8 [91.1, 97.3] | 97.0 ± 0.5 [94.8, 99.0] | 97.6 ± 0.7 [95.8, 99.2] | 96.5 ± 0.2 [94.8, 97.9] | 6.5 ± 0.1 [4.2, 9.3] |
| MegaDescriptor RGB | 1 | 36.5 [29.9, 42.9] | 53.7 [46.8, 60.4] | 61.2 [54.3, 67.9] | 65.9 [60.4, 71.1] | 38.6 [32.4, 44.7] |
| MegaDescriptor Mask | 1 | 55.3 [47.5, 62.3] | 72.5 [66.2, 78.5] | 79.2 [73.3, 84.7] | 72.0 [67.3, 76.3] | 36.3 [29.9, 42.7] |
| MegaDescriptor+ArcFace RGB | 3 | 62.2 ± 2.9 [56.3, 68.0] | 74.5 ± 2.4 [68.6, 79.9] | 78.7 ± 1.5 [73.3, 83.6] | 78.1 ± 0.7 [75.1, 80.9] | 29.6 ± 2.8 [24.9, 33.8] |
| MegaDescriptor+ArcFace Mask | 3 | 81.3 ± 0.2 [75.8, 86.3] | 88.5 ± 0.6 [84.1, 92.3] | 90.5 ± 0.9 [86.4, 93.9] | 87.7 ± 0.8 [84.8, 90.3] | 22.7 ± 0.6 [18.7, 27.4] |
| DINOv2+ArcFace RGB (orig) | 1 | 86.7 [81.8, 91.4] | 92.9 [88.9, 96.1] | 94.1 [90.7, 97.0] | 91.6 [88.5, 94.4] | 17.6 [12.9, 21.8] |
| DINOv2+ArcFace Mask (orig) | 1 | 95.3 [92.1, 97.8] | 97.3 [94.7, 99.2] | 98.4 [96.2, 100.0] | 96.8 [95.1, 98.4] | 5.2 [2.8, 7.8] |

Gepaarte Differenzen Validation (2023) (Pp., **fett** = 95-%-KI schließt 0 aus):

| A − B | R1 | R5 | R10 | mAP | EER |
|---|---:|---:|---:|---:|---:|
| DINOv2+ArcFace Mask − DINOv2+ArcFace RGB | **+10.5 [+7.4, +13.9]** | **+6.9 [+4.4, +9.9]** | **+6.4 [+4.0, +9.2]** | **+6.4 [+4.4, +8.4]** | **-12.8 [-15.9, -9.5]** |
| MegaDescriptor Mask − MegaDescriptor RGB | **+18.8 [+10.9, +27.1]** | **+18.8 [+11.9, +25.4]** | **+18.0 [+11.6, +24.7]** | +6.1 [-0.8, +12.7] | -2.3 [-10.3, +5.7] |
| MegaDescriptor+ArcFace Mask − MegaDescriptor+ArcFace RGB | **+19.1 [+12.9, +25.4]** | **+14.0 [+9.2, +19.1]** | **+11.8 [+7.6, +16.3]** | **+9.6 [+5.7, +13.4]** | **-6.9 [-11.5, -1.3]** |
| MegaDescriptor+ArcFace RGB − MegaDescriptor RGB | **+25.8 [+20.1, +31.7]** | **+20.8 [+16.1, +25.7]** | **+17.5 [+13.1, +22.0]** | **+12.2 [+7.1, +17.7]** | **-9.0 [-15.1, -3.5]** |
| MegaDescriptor+ArcFace Mask − MegaDescriptor Mask | **+26.0 [+20.5, +31.9]** | **+15.9 [+11.3, +20.8]** | **+11.2 [+7.1, +15.9]** | **+15.7 [+12.0, +19.9]** | **-13.6 [-20.3, -6.8]** |
| MegaDescriptor+ArcFace RGB − DINOv2+ArcFace RGB | **-21.8 [-26.9, -17.1]** | **-15.6 [-20.3, -11.4]** | **-12.5 [-16.7, -8.8]** | **-11.9 [-15.1, -8.9]** | **+10.3 [+5.6, +14.7]** |
| MegaDescriptor+ArcFace Mask − DINOv2+ArcFace Mask | **-13.2 [-17.6, -9.3]** | **-8.5 [-12.3, -5.2]** | **-7.2 [-10.6, -4.1]** | **-8.8 [-11.1, -6.7]** | **+16.1 [+12.6, +20.0]** |

**Einschätzung**

- Maske > RGB ist bei allen drei Modellen für Rank-1/5/10 signifikant (Test Rank-1: +18.4 / +20.2 / +18.3 Pp.),
  also weder ein Artefakt des DINOv2-Trainings noch eine Folge des fehlenden Fine-Tunings.
- Fine-Tuning hebt MegaDescriptor um +17 bis +19 Pp. Rank-1 (Test), er bleibt aber signifikant hinter
  DINOv2-B + ArcFace (Test Rank-1: −18.8 RGB, −19.0 Maske). Einschränkung: Hyperparameter wurden für
  DINOv2 gewählt, nicht für MegaDescriptor.
- Die Seed-Streuung ist klein (SD meist < 2 Pp.), die Bootstrap-KIs sind breit (Test Rank-1 ca. ±6–9 Pp.,
  nur 107 bekannte Test-Individuen).
- Die Originalmodelle liegen im Bereich der Neutrainings. Die Paper-Werte für DINOv2 RGB (77.6 / 60.1)
  reproduziert keiner der Läufe (orig 86.7 / 70.2, Neutrainings 84.1 / 65.8) – Herkunft klären.

Zusammenfassung für die Betreuung: `docs/MegaDescriptor_FineTuning_Seeds_Bootstrap.pdf`
(Quelle: `docs/report/`, neu bauen mit `bash docs/report/build.sh`).
