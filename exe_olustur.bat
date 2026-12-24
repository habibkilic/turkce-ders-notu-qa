@echo off
cd /d "%~dp0"
echo PyInstaller kontrol ediliyor...
python -m pip install -q pyinstaller
echo.
echo Tamamen OFFLINE calisan Windows masaustu paketi derleniyor (--onedir)...
python -m PyInstaller --noconfirm --onedir --windowed ^
  --name "TurkceDersNotuAsistani" ^
  --icon "app_icon.ico" ^
  --add-data "ornek_ders_notu.pdf;." ^
  --add-data "app_icon.ico;." ^
  --hidden-import torch ^
  --hidden-import numpy ^
  --hidden-import scipy ^
  --hidden-import sklearn ^
  --hidden-import safetensors ^
  --hidden-import tokenizers ^
  --hidden-import transformers ^
  --hidden-import transformers.models.bert ^
  --hidden-import transformers.models.bert.modeling_bert ^
  --hidden-import transformers.models.bert.tokenization_bert ^
  --hidden-import transformers.models.bert.tokenization_bert_fast ^
  --hidden-import sentence_transformers ^
  --collect-submodules sentence_transformers ^
  --collect-submodules transformers.models.bert ^
  --collect-data transformers ^
  --collect-data sentence_transformers ^
  --collect-data tokenizers ^
  --collect-data kernels ^
  --collect-binaries torch ^
  --collect-binaries tokenizers ^
  --collect-binaries safetensors ^
  --copy-metadata torch ^
  --copy-metadata transformers ^
  --copy-metadata sentence-transformers ^
  --copy-metadata huggingface-hub ^
  --copy-metadata kernels ^
  --copy-metadata tokenizers ^
  --copy-metadata safetensors ^
  --copy-metadata tqdm ^
  --copy-metadata regex ^
  --copy-metadata packaging ^
  --copy-metadata filelock ^
  --copy-metadata numpy ^
  desktop_app.py

echo.
if exist "egitilmis_turkce_qa_model" (
    echo BERTurk QA modeli EXE klasorune kopyalaniyor...
    xcopy /E /I /Y "egitilmis_turkce_qa_model" "dist\TurkceDersNotuAsistani\egitilmis_turkce_qa_model" >nul
)
if exist "yerel_embedding_model" (
    echo Yerel Embedding modeli EXE klasorune kopyalaniyor...
    xcopy /E /I /Y "yerel_embedding_model" "dist\TurkceDersNotuAsistani\yerel_embedding_model" >nul
)
echo.
echo Bitti! Tamamen offline tasinabilir EXE: dist\TurkceDersNotuAsistani\TurkceDersNotuAsistani.exe
pause
