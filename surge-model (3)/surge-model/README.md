# Positive and Negative Surge Model

Computes positive and negative surges in a rectangular open channel. The wave type is decided by the initial
discharge, the final discharge and the end of the channel at which the gate is. Flow velocity, celerity and wave
speed are kept distinct. The page builds the model step by step, verifies it with 93 checks and applies it to the
inputs you type (channel name, dimensions, flows and a gate operation; the Oyan River Dam example is pre-filled), showing the code and the result of every step. The channel name appears in the results, figures and saved files. It also reports the time after the operation at which the wave reaches each place you name, its flooding impact (rise or fall, flow velocity, overtopping) and a plain-language awareness message.

## Files
- `index.html`: the whole web application (self-contained, no build step, no dependencies)
- `positive_negative_surge_model.py`: the same model in Python (`python positive_negative_surge_model.py`)
- `vercel.json`: Vercel settings (static site, no build)
- `build_executable.bat` / `.sh`: optional, build a desktop executable with PyInstaller

## Deploy on Vercel
1. Push this folder to a GitHub repository.
2. On vercel.com choose **Add New, Project**, import the repository.
3. Leave the settings as they are: Framework Preset **Other**, no Build Command, Output Directory `.`
4. Click **Deploy**. Vercel gives you a link like `https://your-project.vercel.app`.

## Run locally
Open `index.html` in a browser, or run `python -m http.server` in this folder and open http://localhost:8000.
