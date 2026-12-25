# Student Academic Risk Prediction

Öğrencilerin devamsızlık, çalışma alışkanlıkları, önceki akademik başarı ve ders yüküne göre akademik risk altında olup olmadığını tahmin eden uçtan uca bir makine öğrenmesi projesi.

## Özellikler

- Sentetik ancak gerçekçi öğrenci veri üretimi
- Sızıntısız eğitim/test ayrımı
- XGBoost tabanlı sınıflandırma pipeline'ı
- Tekil öğrenci tahmini için Streamlit dashboard
- Otomatik ölçüt raporu
- Odaklanmış birim testleri

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/generate_data.py
python train.py
streamlit run app.py
```

## Test

```bash
python -m pytest -q
python -m ruff check .
```

## Tahmin edilen çıktı

Model; GPA, devam, çalışma saati, ödev tamamlama, uyku, ders yükü, internet erişimi, part-time çalışma, ders dışı faaliyet ve aile desteğinden oluşan profili kullanarak risk olasılığı üretir.

## Sınırlılık

Veri sentetik olarak üretilmiştir. Elde edilen sonuçlar araştırma ve prototipleme içindir; gerçek öğrenci kararlarında yalnız yardımcı sinyal olarak kullanılmalıdır.
