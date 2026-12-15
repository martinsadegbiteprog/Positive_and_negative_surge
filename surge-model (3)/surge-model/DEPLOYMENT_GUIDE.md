# Deployment guide: from this folder to a live link on Vercel

This guide takes the **Positive and Negative Surge Model** from a folder on your computer to a public web link,
using GitHub and Vercel. No programming is needed. Allow about 15 minutes the first time.

The website is a single self-contained file (`index.html`). There is nothing to install and nothing to build, so
deployment is only a matter of putting the files on GitHub and telling Vercel to publish them.

Buttons and menus on github.com and vercel.com change from time to time. If a label below differs slightly from
what you see, look for the closest wording.

---

## 1. What is in the folder

| File | What it is |
|---|---|
| `index.html` | The whole web application. Vercel serves this as the home page. |
| `positive_negative_surge_model.py` | The same model in Python, for running on a computer or in a report appendix. |
| `vercel.json` | Tells Vercel this is a plain static site with no build step. |
| `README.md` | The project front page shown on GitHub. |
| `.gitignore` | Tells Git which files not to upload (generated results, caches). |
| `build_executable.bat`, `build_executable.sh` | Optional: build a desktop program from the Python file. Not used by Vercel. |
| `DEPLOYMENT_GUIDE.md` | This guide. |

---

## 2. Before you start

You need:

1. A **GitHub account** (free): https://github.com/signup
2. A **Vercel account** (free "Hobby" plan is enough): https://vercel.com/signup. Choose **Continue with GitHub**
   so that Vercel can see your repositories.
3. This folder, unzipped on your computer.

Check that the folder opens correctly first: double-click `index.html`, press **Run the whole program** and wait
about 25 seconds for "ALL CHECKS PASSED". If it does not run on your computer, it will not run online either.

---

## 3. Put the folder on GitHub

Choose **Method A** (browser only, easiest) or **Method B** (Git on your computer).

### Method A: upload through the GitHub website

1. Sign in to GitHub. Click the **+** at the top right, then **New repository**.
2. **Repository name:** `surge-model` (any name without spaces works).
3. **Description:** Positive and Negative Surge Model (optional).
4. Choose **Public**. (Free Vercel Hobby projects can be deployed from private repositories too, but public
   is simplest and lets your supervisor see the code.)
5. Leave "Add a README", ".gitignore" and "license" **unticked**, because the folder already has its own files.
6. Click **Create repository**.
7. On the new empty repository page, click **uploading an existing file**.
8. Open the unzipped `surge-model` folder on your computer, select **all the files inside it**
   (`index.html`, `vercel.json`, `README.md`, and the others) and drag them onto the GitHub page.
   Drag the *files*, not the folder itself, so that `index.html` sits at the top level of the repository.
   The file `.gitignore` starts with a dot and may be hidden on your computer. It is optional; the site works without it.
9. Scroll down, leave "Commit directly to the main branch" selected, and click **Commit changes**.
10. Check: the repository page should now list `index.html` and the other files at the top level.

### Method B: using Git on your computer

1. Install Git: https://git-scm.com/downloads
2. Create the empty repository on GitHub as in steps 1 to 6 of Method A.
3. Open a terminal (Windows: Command Prompt or PowerShell; Mac: Terminal) and run, replacing the two names:

```
cd path/to/surge-model
git init
git add .
git commit -m "Positive and Negative Surge Model"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/surge-model.git
git push -u origin main
```

4. Sign in when asked. Refresh the repository page: the files should now be listed.

---

## 4. Publish the repository with Vercel

1. Go to https://vercel.com and sign in (with GitHub).
2. Click **Add New...**, then **Project**.
3. Under **Import Git Repository** find `surge-model` and click **Import**.
   If it is not listed, click **Adjust GitHub App Permissions** (or "Configure GitHub App") and allow Vercel to
   see that repository, then return.
4. On the **Configure Project** screen leave everything as it is:
   - **Framework Preset:** Other
   - **Root Directory:** `./`
   - **Build Command:** empty (leave blank or off)
   - **Output Directory:** `.` (a dot), or empty. `vercel.json` sets this for you.
   - **Install Command:** empty
5. Click **Deploy**.
6. Wait about 30 seconds. Vercel shows "Congratulations" and a preview picture of the page.
7. Click **Continue to Dashboard**, then **Visit**. Your link looks like:

```
https://surge-model-xxxx.vercel.app
```

Copy it. This is the link to give your supervisor.

---

## 5. Check that the live site works

Open the link in a browser and test the following:

1. The page title is "Positive and Negative Surge Model" and the **Data** section is visible.
2. Press **Run the whole program**. Steps turn orange one after another, each printing its result, and it ends with
   **ALL CHECKS PASSED** after about 25 seconds (a slow phone may take longer).
3. Press **Save everything to this computer (ZIP)**. A file `surge_model_results.zip` should download.
   Because the site is a normal https page, downloads work here, and in Chrome and Edge the
   **Save to a folder...** button works too.
4. Open the ZIP: it holds `results/` (CSV tables), `figures/` (PNG and SVG), `run_log.txt` and the Python program.

If step 2 does not finish, see section 8.

---

## 6. Using the application (for your supervisor)

1. Open the link. No installation or sign-in is needed.
2. Type the **inputs**: the name of the channel, its width, bed slope, Manning roughness and reach length, and the
   gate operation (the end where the gate is, the initial and final discharge, the time after the operation) and, if you
   wish, the places along the reach (name, distance in km), the bank height and the minimum depth.
   The boxes are pre-filled with the Oyan River Dam example. Optionally choose a CSV of gate operations
   (columns `name, gate, Q_i, Q_f, b`; use **Download a template**) before pressing Run.
3. Press **Run the whole program**. The program has 35 steps:
   - Steps 1 to 8 **build the model**: flow velocity, celerity and wave speed; the initial depth;
     the positive surge relations; the negative surge relations; the rule that decides the wave from
     the initial and the final discharge; `computeSurge`; the parameters at different distances;
     the Saint-Venant solver. Each step shows its code, runs it and prints a result.
   - Step 9 builds the verification harness.
   - Steps 10 to 26 **verify** the model: 16 groups of code, 93 checks, each printed as PASS or FAIL
     with the model value, the reference value and the error.
   - Steps 27 to 35 **apply** it to your channel: the inputs used, the initial state of the flow, your operation, the flooding impact and awareness (with the time after the operation), the four cases
     and five widths, the negative surge at different distances, your operations (if uploaded), four figures,
     and the packaging of the results.
4. Press **Save everything to this computer (ZIP)**.

---

## 7. Updating the site later

Vercel redeploys automatically every time the GitHub repository changes.

1. On GitHub open the repository, click the file to change (for example `index.html`), click the pencil icon,
   edit, and **Commit changes**. Or, with Git: edit the file locally, then
   `git add . && git commit -m "Update" && git push`.
2. Vercel starts a new deployment within seconds. Watch it under **Deployments** in the Vercel dashboard.
3. When it shows **Ready**, refresh your link.

**Custom link:** In the Vercel dashboard open the project, then **Settings**, **Domains**. You can change the
free address to another unused `*.vercel.app` name, or add your own domain if you have one.

**Taking it offline:** Vercel project **Settings**, scroll to **Delete Project**.

---

## 8. If something goes wrong

| Problem | Likely cause and fix |
|---|---|
| Vercel shows **404: NOT_FOUND** | `index.html` is not at the top level of the repository (it is inside a folder). Move the files up one level on GitHub, or set **Root Directory** in the project settings to that folder, then redeploy. |
| The page is a blank white screen | The file may be incomplete after upload. Re-upload `index.html` and compare its size with the original (about 150 KB). Open the browser console (F12) for an error message. |
| Run stops with an error in a step | The step prints the error in red. A common cause is an uploaded operations file in the wrong format; the line under the file box says which columns are needed. Remove the file and run again. |
| Run is very slow or the tab freezes on a phone | Use a laptop or desktop browser. The Saint-Venant steps do a lot of arithmetic. |
| Download does nothing | Allow downloads for the site in the browser, or use **Save to a folder...** in Chrome or Edge. |
| Vercel build fails with "No Output Directory" | Make sure `vercel.json` is in the repository root, or set **Output Directory** to `.` in the project settings. |
| The fonts look different | The page loads Google Fonts when online and falls back to system fonts when it cannot. Results are not affected. |
| Vercel cannot see the repository | In Vercel, **Settings**, **Git**, or in GitHub **Settings**, **Applications**: give the Vercel GitHub App access to the repository. |

---

## 9. Optional: run the Python version

Install Python 3.10 or newer, then in a terminal in this folder:

```
pip install numpy scipy pandas matplotlib
python positive_negative_surge_model.py                 # whole run on the Oyan River example
python positive_negative_surge_model.py --template      # writes a template for your own operations
python positive_negative_surge_model.py --data my_operations.csv
python positive_negative_surge_model.py --record my_discharge.csv
```

The Python and web versions use the same equations and pass the same 93 checks.

---

## 10. Notes for the project report

- The report's Appendix A is the Python listing, and Appendix D describes how to reproduce the results.
  Add the Vercel link and the GitHub repository link to Appendix D so that examiners can open the live version.
- The Oyan example in the web page (width 50 m, 208 m³/s cut to 52 m³/s) uses the published 2024 release of
  208 m³/s. The Python program also stores the base flows Q50, Q90 and Q99 derived from the 2020 to 2025 record.
- The model is frictionless and treats one disturbance at a time. No gauge record of a surge at the Oyan site was
  available, so there is no field validation.
