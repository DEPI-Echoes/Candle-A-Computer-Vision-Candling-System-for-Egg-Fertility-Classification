@echo off
REM Run ONCE from the repository root, on a new git branch.
if not exist "api\main.py" (echo Run this from the repository root. & exit /b 1)
REM Old Streamlit UI and the deployment files that only served it
for %%D in (ui .streamlit deploy) do if exist %%D rmdir /s /q %%D
del /q Dockerfile start.sh .dockerignore DEPLOY.md requirements-app.txt 2>nul
del /q tests\test_ui_styles.py tests\test_live.py tests\e2e_live_browser.py 2>nul
REM Second copy of the ORIGINAL dataset (its train/valid/test splits overlap)
for %%D in (src\data\train src\data\valid src\data\test) do if exist %%D rmdir /s /q %%D
del /q src\data\data.yaml src\data\README.dataset.txt src\data\README.roboflow.txt 2>nul
REM Empty placeholder files
for %%D in (src\evaluation src\tracking) do if exist %%D rmdir /s /q %%D
del /q src\predict.py src\run_train.py src\models\model_factory.py src\pipeline\training_pipeline.py 2>nul
REM One-off evaluation scripts. KEEP evaluation\results\model\eval_report*.json (the app reads them)
del /q evaluation\*.py evaluation\*.json 2>nul
del /q evaluation\results\*.json evaluation\results\model\*.png 2>nul
del /q evaluation\results\model\false_positive_eval.json evaluation\results\model\flexible_inference_eval.json 2>nul
del /q evaluation\results\model\real_world_smoke_v3_2.json evaluation\results\model\threshold_calibration.json 2>nul
REM Old reports. docs\01_PROJECT_OVERVIEW.md stays because the chatbot cites it
for %%F in (docs\*.md) do if /i not "%%~nxF"=="01_PROJECT_OVERVIEW.md" del /q "%%F"
echo Done. Now extract candle_changes.zip into this folder.
