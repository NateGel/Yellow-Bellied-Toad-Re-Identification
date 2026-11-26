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

Ausführen: `bash scripts/run_megadescriptor_ft.sh` → Zeilen
„MegaDescriptor+ArcFace RGB/Mask“ in
`embeddings/comparison_megadescriptor_l384_{val,test}.csv`.

Ergebnisse: _noch ausstehend (Server-Lauf)._
