# Dashboard

Streamlit app (D6, task T037). The app opens on the Home page. The top bar has five pages: Home, Crop recommendation, Fertiliser recommendation, Pest and disease detection and History. Since the client review of 30 Nov 2026 the crop and fertiliser recommendations are separate, each with two ways in: use the map, or type the details. The Model scores page is not in the top bar; `pages/scores.py` stays here for the team.

| Page | What it does |
| --- | --- |
| Home (default, `pages/home.py`) | Landing page: what the dashboard does, with buttons to the Crop recommendation and Pest and disease detection pages and one card per tool. The numbers on it come from the detection contract (conditions per crop) and the four pilot districts. |
| Crop recommendation (`pages/map.py`) | **Use the map**: click a point in Musanze, Nyabihu, Nyagatare or Ruhango. The page shows one recommended crop, or two crops when they fit about equally, with its confidence level (high or medium: how often answers like it were right in testing) and the reasons, then one button per crop, "Get fertiliser advice for <crop>", that opens the Fertiliser page with that crop chosen. Where nothing tested is reliable enough (a season other than B, or more than 20 km from any surveyed field) it says so and gives no crop, never one crop with a low confidence. Then it shows the soil, elevation, satellite values, weather and NISR crop shares used for that point. In each district the answer comes from the method that named the right crop first more often in testing on new fields there (the tuned Random Forest or the expert rules, B1); today that is the tuned Random Forest in all four districts. The **Evaluation view** switch in the sidebar shows both methods side by side, with their tested scores, crop by crop. The page opens on season B, the only season with labelled data; today's season is marked and can be picked, and gets no answer because it was never tested. Under the answer, a crop profile (since 26 Nov 2026) shows each recommended crop: an animated drawing, its names in English, Kinyarwanda and Latin, four short facts, the varieties for Rwanda with those that fit the field's elevation first (each drawn in its own colours: bean seed, potato skin and flesh, maize kernels, rice grain), what to watch out for, how farmers get seed and fertiliser through the Smart Nkunganire System, and the numbered sources. **Type the details**: district, season, and if known the latitude and longitude, field elevation and soil test values. Coordinates inside a pilot district get exactly the map's answer for that point. A district alone gets the district-level answer of the expert rules (`POST /v1/recommend`, through the sidebar's data source), labelled "District-level answer from the expert rules" and shown only with a medium reliability; otherwise "No reliable answer for this district and season. Please ask the local agronomist.", with the ranked crops in a closed "What the expert rules say". |
| Model scores (not in the top bar) | How well every model did in the official evaluation (reports/eval_v2): main score of the 18 combinations on both tests, the score in each district, overall scores (accuracy, balanced accuracy, macro-F1, weighted F1, Cohen's kappa), and precision, recall and F1 of each crop in each district. Then the three tuning rounds (reports/tuning_v1, tuning_v2 and tuning_v3): every method with the protocol settings and tuned, and why the Random Forest of the third round is the model on the map, with how often it is right when it is sure. |
| Fertiliser recommendation (`pages/fertiliser.py`) | **Use the map**: pick the field as on the crop page; the page shows the district and the soil values the map uses there and asks which crop will be planted, starting from the crop passed from the crop page or the crop recommended at that point. **Type the details**: the crop, and if known the district and soil test values. Then the fertiliser card from the rule engine: product, rate, timing, source with page and link, and the Interim label, under the note "These are interim national rates from published sources until the RAB guideline is available. Organic manure and compost are not covered yet." If no rule fits, it says so and shows no rate. The API serves the same answer as `POST /v1/fertiliser` (contract 1.5, `docs/api_contracts.md`, section 3b). |
| Pest and disease detection (`pages/diagnosis.py`) | Pick the crop, add one leaf photo, and the page calls `POST /v1/detect` on the crop health detection service (CV workstream, port 8002). It shows the diagnosis with its confidence, "uncertain", or what to fix in the photo. |
| History (`pages/history.py`) | The saved answers (since 30 Nov 2026, a small prototype of persistence). Type a name and choose "View as: Farmer or Agronomist" in the sidebar (demo roles, not a login). Each crop answer, fertiliser answer and diagnosis result shown to a named user is saved once (a rerun saves nothing more). A farmer sees their own records; an agronomist sees all of them, with counts by kind, district, crop and diagnosed disease, for example "Fall armyworm: 3 detections this week (5 in all)". |

Run from this folder (Python 3.12 or newer, because of the pinned library versions):

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

`python -m streamlit` also works when the `streamlit` command is not on the PATH, which happens on Windows when pip installs into the user folder.

`requirements.txt` includes `01-crop-recommendation/requirements-eval.txt`, so the map page trains its model (the tuned Random Forest, scikit-learn) with the same library versions as the official evaluation. Training takes a few seconds, once, when the map page first opens.

## Look and navigation

`ui_theme.py` holds the shared look: the crop-row background, the frosted panel, the top bar with one pill
button per page (the current page is filled), cards and form widgets. Every text colour has a contrast ratio of at
least 4.5:1 against its own background (WCAG AA, checked by `03-shared/tests/test_theme_contrast.py`), captions are
shown at full opacity, and the main panel uses about 94% of the window width. `app.py` applies it once before running
the page, so the pages themselves stay plain Streamlit. `rec_ui.py` adds the parts that the Crop recommendation,
Fertiliser recommendation and Model scores pages share with the Pest and disease detection page: numbered steps, card headings, and the answer shown
as a confidence badge, the crop name and a bar. The sidebar keeps the settings, as cards under a small crop-row
banner: your name and role, the data source, and the settings of the open page (Evaluation view, detection service
URL). Settings that only the team needs carry a "For the team" tag. It starts closed so the pages get the full width;
the >> button at the top left opens it. `.streamlit/config.toml` sets the green theme; Streamlit reads it when the app is
started from this folder.

## Crop profile (map page)

- Data and fit logic: `01-crop-recommendation/src/recommendation/crop_profiles.py` and `rules/crop_profiles.yaml`. Every claim cites a source; the page numbers the sources in IEEE style.
- Drawings: `crop_art.py`. Every picture is an original SVG drawing (no photos), so it works offline and needs no licence. The scenes are animated with CSS only (plants grow, leaves sway, the season B rain falls) and stand still for anyone whose system asks for reduced motion.
- Layout: `crop_ui.py`. One crop gets one profile, two crops get one tab each. Potato shows its first 8 varieties and folds the rest.

## Pest and disease detection page

Start the detection service from the [Agriculture-CV](https://github.com/annychristelle/Agriculture-CV)
repository (it needs the trained models in its `models/` folder):

    uvicorn api.detect.main:app --port 8002

The page calls `http://127.0.0.1:8002` by default. Change it in the sidebar, or set `DETECT_API_URL`.
The contract is `docs/api_detect.md` in that repository.

## Crop recommendation page: map

- The map needs `folium` and `streamlit-folium`. Without them, the page still works with the latitude and longitude boxes under the map.
- Logic: `01-crop-recommendation/src/recommendation/map_model.py` (explained in that folder's README). The page only displays what that module returns.
- What the map shows: district outlines (geoBoundaries, Open Data Rwanda, CC BY 4.0), with the four pilot districts in green and their names written on the map, and one dot per 2 km block with CIAT fields, under the legend "Green: the four pilot districts. Dots: 2 km blocks with surveyed fields." It never shows a farm's GPS point. Drawing: `map_ui.py`.
- On Colab, `01-crop-recommendation/notebooks/03_xgboost_training_and_map_colab.ipynb` starts this app and prints a link.

## Model scores page

- Logic: `01-crop-recommendation/src/models/model_scores.py`. It recomputes every number from the committed result files (summaries, results per district and confusion counts), and a test checks that the main score it recomputes equals the official one for every model, district and test.
- Nothing on this page is trained or tuned: it only reads `01-crop-recommendation/reports/eval_v2` and the three tuning rounds, `tuning_v1`, `tuning_v2` and `tuning_v3`.

## How the rules are shown

- Crop recommendation page, closed expander "How the expert rules work" (`rules_ui.py`): every crop and factor of `01-crop-recommendation/src/models/rules/crop_suitability.yaml` (variable, good range, tolerated range, source), read when the page is drawn; how a crop is scored (1 inside the good range, 0.5 inside the tolerated range, 0 outside, a missing value skipped; the crop score is the mean; below 0.5 for every crop, no answer); the file and the code that reads it (`01-crop-recommendation/src/models/expert_baseline.py`); and for the current field each factor's value and score, through `explain_row` and `score_factor` of that code.
- Fertiliser recommendation page, closed expander "Where these rates come from" (`fert_ui.py`): the rule or rules of the crop from `fertiliser_rules.yaml`, read when the page is drawn, with product, rate, timing, and the source with its page and link.

## History page

- Storage: `history.py`, one SQLite table (`records`: id, time in UTC, user name, role, kind, district, season, latitude and longitude, a short summary of what was asked, the answer, its confidence and the model or rules version) in `03-shared/dashboard/.history/history.sqlite`. The folder is in `.gitignore`, so the database stays on the computer that runs the app and is never committed.
- Privacy: a place is kept only for a point the user clicked or typed, rounded to 2 decimals (about 1 km). The GPS points of the CIAT survey fields are never shown or stored. Nothing is saved until a name is typed, and mock (placeholder) answers are not saved.
- The name and role are kept in session keys and reloaded into the sidebar widgets on each run, so they survive a page switch.

## Fertiliser recommendation page

- Logic: `fert_ui.py` reads `01-crop-recommendation/src/recommendation/rules/fertiliser_rules.yaml` each time it draws a card and asks the rule engine (`fertiliser_engine.py`), the same as the API. The dashboard holds no rate.
- The map's soil values are estimates (iSDAsoil), not a soil test, so they are shown but not used for the rates. Typed soil test values go to the rules; today no rule depends on soil, and the page says so.
- The field picked on the map is shared with the crop page, and so is the trained model (built once, `map_ui.recommender`).

## Crop recommendation page: typed details

A district typed without coordinates is answered by `POST /v1/recommend` on the expert rules, through the data source in the sidebar. Baseline mode (default) runs the real recommendation service on the B1 expert rules inside the app, so no server is needed. It needs the files in `01-crop-recommendation/src/recommendation` and `01-crop-recommendation/src/models`.

Mock mode uses the in-process stub from `03-shared/apis`. The data is placeholder data and the page says so.

Live mode calls a running service over HTTP. From the repository root, start the real service with:

    python -m uvicorn service:app --app-dir 01-crop-recommendation/src/recommendation --port 8001

or the stub with `cd 03-shared/apis` and `uvicorn stub_app:app --port 8001`.

Then choose "Live service" in the sidebar.

This part of the page only shows what the API returns. Nothing is computed or invented in the dashboard. When the real service replaces the stub, no dashboard code changes as long as the contract version stays the same.

## Tests

From the repository root: `python -m pytest 03-shared/tests -q`.
