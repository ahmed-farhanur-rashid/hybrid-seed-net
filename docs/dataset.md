# Dataset evidence

Ujjal and the project team own provenance, acquisition and agricultural label definitions. Images depict individually photographed seeds on a common surface and camera angle according to the team. The source/licensing label represents the supplied category. Visible physical condition includes breakage and dark spots. Legal certification, germination and lot-level independence require other evidence.

| Source / crop / condition | Team wave 1 | Team wave 2 | Local files |
|---|---:|---:|---:|
| licensed / kumra / bad |153|556|709|
| licensed / kumra / good |559|177|736|
| licensed / usta / bad |575|8|583|
| licensed / usta / good |660|93|753|
| unlicensed / kumra / bad |72|627|699|
| unlicensed / kumra / good |664|104|768|
| unlicensed / usta / bad |121|68|189|
| unlicensed / usta / good |569|184|753|

The local dry run measured 5,190 files, 5,190 CSV rows, 12,108,623,285 image bytes (11.28 GiB), zero missing paths and zero extra paths in the two source trees. Extensions were 3,618 JPG, one JPEG, 1,450 HEIC and 121 DNG. All DNG-named files had the JPEG magic prefix. SHA-256 on the 150 files sharing a byte size confirmed 70 byte-identical cross-class pairs across 70 families and zero same-class exact pairs. All other files had unique lengths. Eight selected images were decoded for the local contact sheet under `outputs/reports/contact-primary_v1/`. Phase two subsequently decoded all 5,190 files, reconciled the byte and oriented pixel digests, quarantined the 140 contradictory records and froze the 5,050 eligible IDs.

The team's earlier exclusion of 190 zero-byte files and three missing Wave 1 entries is historical evidence. The present CSV has columns `image_name,relative_path,license_type,crop_type,quality`. The historical wave totals 3,373 and 1,817 cannot be assigned to individual rows from these columns. Filename sequences, timestamps and perceptual similarity do not establish shared specimens or video capture.

## Audit contract

Versioned audit bundles under `data/manifests/<version>/` contain a byte-preserved source CSV, a canonical CSV, JSON metadata and unique near-pair CSV. UUIDv5 uses a fixed namespace and original relative key. IDs survive migration of the configured raw root, representation changes and content verification. Renaming the source-relative file requires an explicit identity crosswalk. Missing and extra entries, contradictory folder/CSV labels, decode errors and content conflicts receive exclusion reasons. A matching extension alone does not establish decodability. All members of a contradictory byte or oriented RGB pixel family are quarantined in the derived eligible view. The first eligible path in canonical order represents a same-label family. Text annotation or raw label changes require team review. No primary eligible manifest was written in Phase 1.

The schema stores original path, byte digest, RGB pixel digest including dimensions, detected format, dimensions, three string labels, joint index, eligibility, reason and optional wave/capture/lot/specimen identifiers. Supplied identifiers require an evidence field. IDs used for grouping should be globally meaningful within each field. pHash uses a 32 × 32 luminance DCT, an 8 × 8 low-frequency block and a Hamming threshold of four. Each unordered pair is considered once with bounded vector memory. A near match is a review lead.

Phase two uses 3,031 training and 757 validation IDs, with 1,262 confirmatory IDs reserved. The private immutable assignments preserve the eligible near-pair components. Group membership reflects measured similarity. Row-level collection waves remain unknown. The native study loader reads one of three lossless PNG representations and its aligned supports from the verified cache. The phase-two master archive remains historical. [Current cache contract](preprocessing.md) All six reported controls retain every validation image through fallback or train-fitted imputation. [Freeze verification and observed mask failures](phase_two.md)
