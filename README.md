# Argument Mining Pipeline

**Matches opinions to topics, labels each one as Claim, Evidence, Counterclaim or Rebuttal, and summarises what was said about a topic. Built with pretrained NLP models, no labelled training required.**

Built during my internship on the LLM team at NewMind AI (2025).

*[Türkçe açıklama aşağıda](#türkçe)*

![Topic analysis panel](assets/konu-analizi.png)

## How it works

```
opinion text
     │
     ▼
1. Topic matching ─── Sentence-Transformers (paraphrase-MiniLM-L6-v2)
     │                embed opinions and topic statements, pick the
     │                topic with the highest cosine similarity
     ▼
2. Argument type ──── zero-shot classification (facebook/bart-large-mnli)
     │                Claim · Evidence · Counterclaim · Rebuttal
     ▼
3. Topic summary ──── Flan-T5 Large
                      prompt = topic + labelled opinions → short conclusion
```

The pipeline was run end to end on **27,099 opinion segments** and **4,024 topic statements** from an English argumentative-text dataset (GPU on Colab). The results are saved in [`data/`](data):

| File | Contents |
| --- | --- |
| `opinions.csv` | Opinion segments with their topic id |
| `topics.csv` | Topic (position) statements |
| `classified_opinions.csv` | Predicted argument type and confidence for every opinion |
| `conclusions.csv` | Concluding statements |

The full process, step by step, is in [`NewMind_Sosyal_Medya_Analizi.ipynb`](NewMind_Sosyal_Medya_Analizi.ipynb).

## Demo app

[`app.py`](app.py) is a two-tab Gradio app:

- **Add Comment:** type an opinion; it is matched to the closest topic and given an argument type.
- **Analyze Topic:** enter part of a topic; the app lists the matching comments and writes a summary with Flan-T5.

![Add comment panel](assets/yorum-ekle.png)

## Tech

Python · pandas · Hugging Face Transformers · Sentence-Transformers · PyTorch · Gradio · Matplotlib

## Run it

```bash
pip install -r requirements.txt
python app.py
```

The models (about 5 GB in total) are downloaded on first run. A GPU is recommended for the notebook.

## Next steps

- Fine-tune a classifier on the labelled segments and compare it with the zero-shot baseline.
- Batch the zero-shot pipeline (the notebook classifies one text at a time).

---

## Türkçe

# Argüman Madenciliği Hattı

**Görüşleri konularla eşleştirir, her birini İddia (Claim), Kanıt (Evidence), Karşı İddia (Counterclaim) veya Çürütme (Rebuttal) olarak etiketler ve bir konu hakkında söylenenleri özetler. Etiketli eğitim verisi gerektirmeyen, önceden eğitilmiş NLP modelleriyle kuruldu.**

NewMind AI'da LLM ekibindeki stajım sırasında geliştirdim (2025).

### Nasıl çalışıyor

1. **Konu eşleştirme:** Sentence-Transformers (`paraphrase-MiniLM-L6-v2`) ile görüşler ve konu cümleleri vektöre çevrilir, kosinüs benzerliği en yüksek konu seçilir.
2. **Argüman türü:** `facebook/bart-large-mnli` ile sıfır atış (zero-shot) sınıflandırma yapılır: Claim, Evidence, Counterclaim veya Rebuttal.
3. **Konu özeti:** Flan-T5 Large, konu ve etiketli görüşlerden kısa bir sonuç metni üretir.

Hat, İngilizce bir argümantatif metin veri setindeki **27.099 görüş parçası** ve **4.024 konu cümlesi** üzerinde baştan sona çalıştırıldı (Colab GPU). Sonuçlar [`data/`](data) klasöründe, adım adım süreç [`NewMind_Sosyal_Medya_Analizi.ipynb`](NewMind_Sosyal_Medya_Analizi.ipynb) not defterinde.

### Demo uygulama

[`app.py`](app.py) iki sekmeli bir Gradio uygulaması:

- **Yorum Ekle:** Yazılan görüş en yakın konuyla eşleştirilir ve argüman türü tahmin edilir.
- **Konu Analizi:** Konu başlığından bir parça girilir; ilgili yorumlar listelenir ve Flan-T5 ile özet çıkarılır.

### Teknolojiler

Python · pandas · Hugging Face Transformers · Sentence-Transformers · PyTorch · Gradio · Matplotlib

### Çalıştırma

```bash
pip install -r requirements.txt
python app.py
```

Modeller (toplam yaklaşık 5 GB) ilk çalıştırmada indirilir. Not defteri için GPU önerilir.

### Sonraki adımlar

- Etiketli parçalar üzerinde bir sınıflandırıcıyı ince ayarlayıp (fine-tune) sıfır atış sonucuyla karşılaştırmak.
- Sıfır atış hattını toplu (batch) çalışacak hale getirmek (not defteri metinleri tek tek sınıflandırıyor).
