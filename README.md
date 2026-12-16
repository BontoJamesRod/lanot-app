# Lanot app (prototype)

Live: https://bontojamesrod.github.io/lanot-app/

Lanot suggests an abaca fiber grade (PNS/BAFS 180:2016 grade codes) from a photo, and a licensed grader confirms it. The grader decides every grade. It runs fully on the phone and works offline after the first visit. Records stay in the browser on that device.

**Prototype.** The model learned from public photos only (5 grades, 90.9% on held-out bundles, Cohen's kappa 0.89). It has not been checked against licensed graders on Bicol fiber yet.

## What it does

- Checks each photo for light, blur and resolution, and offers a retake when the photo or the model is unsure
- Suggests a grade with how sure it is; the grader picks the final grade from the full standard list
- Saves a quality record with a QR code; share, print or delete it
- Grade mix and search across records
- Export to CSV for Excel, and back up or restore all records as a file (records live only on the phone, so back up often)
- Installs to the home screen on Android and iPhone

This repository holds only the built web app. Source code, training and data are kept private.

## Credits and licenses

- Training photos: "Abaca" dataset by Kenans Workspace, Roboflow Universe, CC BY 4.0.
- Font: Atkinson Hyperlegible Next, Braille Institute, SIL Open Font License 1.1 (fonts/OFL.txt).
- ONNX Runtime Web 1.31.1, MIT License, Microsoft.
- qrcode-generator 1.5.2, MIT License, Kazuhiko Arase.
- Background: botanical corner frame supplied by the team.

