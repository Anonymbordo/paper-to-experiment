# Paper to Experiment

Bir PDF/makale bağlantısını ve isteğe bağlı resmî kod deposunu okuyup **tek iddia, tek baseline ve tek ana metrik** için gerçek Python deneyi yürüten araştırma ajanı.

**İlk sürüm:** LLM kaynakları okur, aday iddiaları karşılaştırır, kaynaklı bir JSON planı seçer ve o girdiye özel deney kodu üretir. Python araçları kanıtları/protokolü kontrol eder, smoke test ve ana deneyi çalıştırır, kaydedilen tahminlerden metrik hesaplar ve rapor/notebook üretir. Çekirdekte makale adı veya makaleye özel anahtar kelimeyle deney seçimi yoktur.

## Teslim edilen demo

- [Üç adayın karşılaştırılması](research/CANDIDATES.md)
- [Gerçek deney raporu](artifacts/demo/REPORT.md)
- [Donmuş deney planı ve kanıtları](artifacts/demo/plan.json)
- [Gerçek ölçümler](artifacts/demo/full/metrics.json), [test tahminleri](artifacts/demo/full/predictions.csv)
- [Ajan adımları](artifacts/demo/trace.jsonl), [LLM istek/yanıt kayıtları](artifacts/demo/bridge/)
- [Eksik bilgi kontrolleri](artifacts/demo/negative_control.json)
- [Colab notebook](artifacts/demo/reproduce.ipynb)

Demo makalesi yalnızca girdidir: **mixup: Beyond Empirical Risk Minimization**. CIFAR-10 üzerinde küçük CNN, 5.000 eğitim/2.000 test örneği, 20 epoch, seed42; mixup ve ERM. Tam makale yeniden üretimi değildir. Plan ve kod test sonucu görülmeden dondurulur. Son epoch kullanılır; iyi sonuç bulmak için test üzerinde ayar aranmaz.

**Gerçek sonuç:** ERM hata oranı **%33,45**, mixup **%38,70**; mixup **5,25 yüzde puan daha kötü**. Bu küçük protokolde iddia desteklenmedi. Ana koşu RTX4050 üzerinde31,735 saniyede tamamlandı; iki kol800'er güncelleme yaptı. Sonuç tam makale koşulları için bir çürütme değildir. [CPU notebook smoke doğrulaması](artifacts/notebook_cpu_validation/verification.json) da geçti; hosted Colab veya canlı bağımsız API koşusu yapılmadı.

## Kurulum

Python 3.10+; demo için PyTorch/torchvision ve yaklaşık 1 GB veri/çıktı alanı gerekir. Git yalnızca uzak repo verildiğinde gereklidir.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[demo,test]"
```

Linux/Colab ortamında venv etkinleştirmesi `source .venv/bin/activate` olur. Yerelde kurulu PyTorch'un CPU/CUDA çeşidi korunabilir. Bu oturumda eksik PDF/test paketleri `.vendor/` içine kuruldu; `pte.py` bu yerel dizini de destekler.

## Yeni bir makaleyle bağımsız ajanı başlatma

OpenAI uyumlu JSON Chat Completions API'si için anahtarı ve erişiminizdeki model adını ortam değişkeni olarak verin. Anahtar kodda/raporda saklanmaz.

```powershell
$env:OPENAI_API_KEY = "kendi-anahtariniz"
$env:PTE_MODEL = "erisiminizdeki-model-adi"
python pte.py run --paper "https://arxiv.org/abs/MAKALE_ID" --repo "https://github.com/YAZAR/REPO" --output artifacts/yeni-deney --budget-seconds 600
```

Yerel PDF için `--paper makale.pdf`; kod yoksa `--repo` seçeneğini atlayın. Doğrudan PDF, arXiv abstract linki ve standart `citation_pdf_url` metadata'sı desteklenir. Taranmış PDF için OCR bu sürümde yoktur; metin çıkarılamazsa işlem durur. `OPENAI_BASE_URL` ile başka uyumlu API adresi kullanılabilir. `--constraints` donanım/veri/deney kısıtlarını LLM'e iletir. `--max-steps` varsayılan20; süre bütçesi ana deney alt sürecine uygulanır, LLM maliyetine veya toplam indirme süresine uygulanmaz.

API sağlayıcısı için HTTP sözleşme testleri geçti; **bu oturumda ayrı API anahtarı olmadığı için canlı API çıkarımı doğrulanmadı**. Örtük sahte LLM veya sabit plana dönüş yoktur: kimlik bilgisi eksikse açık hata verir.

## Mevcut LLM oturumuyla çalışma: bu demoda kullanılan yol

```powershell
python pte.py run --paper makale.pdf --repo yerel-resmi-repo --output artifacts/oturum --provider bridge
```

Komut bir `bridge/NNN.request.json` üretir ve75 koduyla LLM yanıtını beklediğini bildirir. Mevcut LLM bu dosyadaki talimat, kaynak kataloğu ve araç sonuçlarını okur; `{action, arguments, reason}` JSON eylemini üretir. Bir sonraki araç çağrısını LLM seçer.

```powershell
python tools/bridge_reply.py artifacts/oturum llm-eylemi.json
```

Bu yardımcı yalnızca yanıtı bekleyen isteğin hash'iyle bağlar; plan/eylem seçmez. Her eylem ve gerçek araç sonucu `trace.jsonl` içine yazılır. Demo, bu konuşmadaki LLM tarafından bu yolla yönetildi. Bu mod kendi başına arka planda yeni LLM çağırmaz; dış LLM oturumunu taşıma katmanı olarak kullanır. Bağımsız otomatik çalışma için yukarıdaki API modu gerekir.

## Aynı deneyi LLM olmadan tekrar çalıştırma

```powershell
python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', train=True, download=True)"
python tools/replay.py --from-run artifacts/demo --output artifacts/tekrar --data-dir data
```

CPU için `--device cpu` ekleyin; bu değişiklik yeni rapora yazılır. Bu komut **donmuş deneyi tekrarlar**, yeni makale inceleyen ajan koşusu değildir. Her çalıştırma yeni klasör ister. Büyük veri ve model checkpoint'leri Git'e konmaz; deney yeniden üretir. ZIP tesliminde mevcut checkpoint'ler de bulunur.

Colab'da `artifacts/demo/reproduce.ipynb` dosyasını açıp hücreleri sırayla çalıştırın. Notebook deneyin birebir kodunu ve planını içerir; LLM veya API anahtarı gerektirmez. CUDA yoksa CPU değişikliği kaydedilir. Smoke kontrolü geçmeden ana deneye geçmez. **Hosted Colab üzerinde çalıştırıldığı iddia edilmez**; doğrulama yeri raporda yazılıdır.

## Kanıt ve yürütme sözleşmesi

Kaynaklar `paper:p5` veya `repo:train.py` gibi kimliklerle, sayfa/dosya yolu ve içerik hash'iyle saklanır. Plan; makalede bildirilen, kodda görülen ve ajanın önerdiği ayarları ayrı `origin` alanlarında tutar. Kaynak alıntısı doğrulanamazsa veya çözümlenmemiş kritik eksik varsa yürütme engellenir. PDF ligatürleri için Unicode NFKC/boşluk normalizasyonu yapılır; anlamsal destek otomatik olarak ispatlanmış sayılmaz.

Araçlar: `read_sources → submit_plan → write_experiment → smoke_test → run_experiment → negative_control → report → finish`. LLM sıralamayı yönetir; zorunlu önkoşullar Python tarafından uygulanır. Kontrol deneyi smoke öncesinde de yapılabilir.

Üretilen Python kodu `--plan`, `--output`, `--data-dir`, isteğe bağlı `--smoke` alır. `predictions.csv`, `split.json`, `checks.json` üretir. İki kolun tahminleri aynı test satırında tutulur. Metrikler deneyin Python ölçüm katmanında yeniden hesaplanır; plan veya LLM'den metrik kabul edilmez. V1 metrikleri: `error_rate`, `accuracy`, `mae`, `rmse`.

Kanıt kaldırma kontrolü seed, iddia alıntısı ve kaynak dosyasını ayrı ayrı çıkarıp **gerçek executor** üzerinden çalışmayı dener. Başarılı kontrol, deney alt sürecinin hiç başlamaması demektir. Bu deterministik denetim ajan sisteminin parçasıdır; LLM'in tek başına her eksiği bulduğunun kanıtı değildir.

## Doğrulama

```powershell
python -m pytest -q
python pte.py verify --run artifacts/demo
python pte.py control --run artifacts/demo
```

Testler eksik/uydurulmuş kanıt, kritik ayar eksikliği, bütçe, bozuk kaynak, veri sızıntısı, eşitsiz eğitim, metrik yeniden hesaplama, eski bridge yanıtı ve API HTTP sözleşmesini sınar. API testleri mock kullanır; canlı LLM testi diye raporlanmaz.

## V1 sınırları

- Tek LLM/tek ajan; alt ajan yok. Genel akış başka PDF'leri alır ve yeni kod üretir, fakat uçtan uca bilimsel doğrulama yalnızca teslim edilen demo için yapılmıştır.
- Her makaleyi çalıştırma garantisi yoktur. Eksik kritik bilgi, erişilemeyen veri veya eksik bağımlılık açık engeldir; model sonuç uydurmadan `stop` çağırabilir. Kaynak repo kodu otomatik çalıştırılmaz.
- Yerel alt süreç bir işletim sistemi güvenlik sandbox'ı değildir. API anahtarları alt süreç ortamından çıkarılır, timeout vardır; RAM/VRAM için OS seviyesinde sert kota yoktur. Güvenilmeyen üretilmiş kod için ayrı container/VM gerekir.
- Bu sürüm başarısız koşunun dosyalarını üzerine yazmaz; önceki çıktılar `failed_smoke_001` benzeri klasörde korunur. Başarılı smoke öncesinde uygulama hataları kod sürümleri korunarak onarılabilir; başarılı smoke sonrasında kod donmuştur. Yeni bilimsel plan yeni run klasörü kullanır. Veri edinme ve Python bağımlılıkları açık hazırlık adımlarıdır.
- Tek-seed küçük testten istatistiksel anlamlılık veya tam makale doğruluğu sonucu çıkarılmaz. Olumsuz sonuç da olduğu gibi raporlanır.

Kaynak lisans/atıfları: [aday araştırması](research/CANDIDATES.md), [THIRD_PARTY.md](THIRD_PARTY.md).
