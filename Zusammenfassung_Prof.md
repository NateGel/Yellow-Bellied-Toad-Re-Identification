# Individuen-Re-Identifikation Gelbbauchunke (*Bombina variegata*)

**Aufgabe.** Wiedererkennung einzelner Tiere am Bauchmuster. Eingabe: ein neues Foto. Ausgabe: sortierte Liste von Galerie-Bildern + Cosine-Ähnlichkeit zum besten Treffer.

## Datensatz und Splits
Temporaler Split nach Aufnahmejahr — d. h. zukünftige Jahre werden gegen vergangene getestet.

| Split | Bilder | Individuen | Jahre |
|-------|-------:|-----------:|-------|
| Train (Galerie) | 2 368 | 916 | 2019–2022 |
| Val (Query)     | 369   | 243 | 2023 |
| Test (Query)    | 544   | 380 | 2024 |

- Ø ~2,6 Bilder pro Individuum, Median-Galeriegröße = 1.
- 31 % der Val-Queries und 65 % der Test-Queries gehören zu Individuen, die in der Galerie nicht vorkommen („neue" Individuen).

## Wie Bilder in Training und Auswertung einfließen
Drei Fälle, je nachdem wo ein Individuum vorkommt:

| Individuum vorkommt … | Im Training | Als Query | Als Galerie-Distraktor |
|---|---|---|---|
| nur im Train (z. B. nur 1 Bild) | ja, eigenes ArcFace-Klassen-Zentrum | nein | ja — kann als falscher Nachbar erscheinen |
| im Train **und** in Val/Test | ja | ja, Closed-Set | ja, korrekter Treffer für sich selbst |
| nur in Val/Test (nicht im Train) | nein | ja, Open-Set („neu") | nein |

Wichtig: man braucht **insgesamt** 2 Bilder über die Splits hinweg, um eine ID closed-set testen zu können — nicht 2 im selben Split. Ein Individuum mit nur 1 Train-Bild und 1 Val-Bild ist also voll testbar.

## Auswertungs-Logik
- **Closed-Set (Rank-1/5/10, mAP)**: nur Queries, deren ID in der Galerie ist. Für jede Query: nächste Galerie-Embeddings per Cosine bestimmen, prüfen ob die richtige ID darunter ist.
- **Open-Set (EER)**: alle Queries. Für jede Query: Distanz zum besten Galerie-Treffer berechnen. Schwellenwert τ scannen:
  - FAR (False Accept Rate) = Anteil **neuer** Queries, die fälschlich akzeptiert werden.
  - FRR (False Reject Rate) = Anteil **bekannter** Queries, die fälschlich abgelehnt werden.
  - EER = Punkt an dem FAR ≈ FRR. Schwellenwert dort: val τ = 0,462, test τ = 0,433.
- Singletons im Train können nicht in Triplet-/Contrastive-Losses verwendet werden (kein Positiv-Paar). ArcFace hat dieses Problem nicht: jede ID = eine Klasse, das Klassen-Zentrum wird auch aus 1 Bild gelernt.

## Modell und Training
- **Backbone:** DINOv2 ViT-B/14 (self-supervised vortrainiert, 86 M Parameter). Letzte 6 Transformer-Blöcke fine-getuned, Backbone-LR 10× kleiner als Head-LR.
- **Projektions-Head:** Linear → BN → ReLU → Linear → BN → 512-d Embedding, L2-normalisiert.
- **Loss:** ArcFace, Winkel-Margin m = 0,5 rad, Skala s = 64, via `pytorch-metric-learning`.
- **Sampling:** PK-Sampling (mehrere Bilder pro ID pro Batch, soweit verfügbar).
- **Schedule:** 5 Warm-up-Epochen (Backbone gefroren, nur Head trainiert) + ~40 Fine-Tune-Epochen (Backbone entfrostet), Cosine-Annealing-LR.
- **Augmentierung:** Horizontaler Flip, milde Color-Jitter, kleine Rotation (mild gewählt, weil das Bauchmuster das Klassifikationsmerkmal ist).
- **Best-Checkpoint:** nach Val-Rank-1 ausgewählt.
- **Retrieval:** FAISS `IndexFlatIP` über L2-normalisierte Embeddings = Cosine. 3-fache deterministische Test-Time-Augmentation (Flip + leichte Crops), Mittelwert, danach erneute L2-Normalisierung.

## Modellvergleich (alles mit selbem Trainings-Schema)
| Konfiguration | Params | Val R-1 | Val mAP | Val EER | Test R-1 | Test mAP | Test EER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen DINOv2-S (Baseline, kein Fine-Tune) | 22 M  | 6,7 %  | 44,5 % | 42,5 % | 4,8 %  | 42,4 % | 40,3 % |
| DINOv2-S + ArcFace          | 22 M  | 68,2 % | 81,3 % | 29,0 % | 48,4 % | 72,3 % | 30,5 % |
| DINOv2-B + ArcFace (gewählt)| 86 M  | 86,7 % | 91,6 % | 17,8 % | 70,2 % | 84,3 % | 22,9 % |
| DINOv2-L + ArcFace (regularisiert) | 304 M | 66,7 % | 82,6 % | 31,2 % | 49,5 % | 77,2 % | 35,6 % |

DINOv2-L wurde mit zusätzlicher Regularisierung trainiert (4 statt 6 entfrostete Blöcke, Batch 32 statt 64).

## Was getestet, aber nicht übernommen wurde
- **k-Reciprocal Re-Ranking** (Zhong et al., CVPR 2017; k1=20, k2=6, λ=0,3): senkte Rank-1 (Val 86,7 → 77,3 %; Test 70,2 → 64,9 %) und mAP. Methode für dichte Galerien (Market-1501 ~17 Bilder/ID) ausgelegt; hier nur ~2,6 Bilder/ID → aus der Pipeline entfernt.
- **Grayscale-Variante** der Muster (statt Color-Crop): kein Unterschied bzw. leicht schlechter.
- **DINOv2-L**: Train-Loss kollabiert auf ~10⁻⁴ (Memorierung), Val-Metriken fallen wieder. Übernommen wurde DINOv2-B.
