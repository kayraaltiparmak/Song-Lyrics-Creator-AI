# Arabesk Şarkı Sözü Üreticisi

Kullanıcının verdiği başlangıçtan dört dizelik Türkçe arabesk söz üretmeyi hedefleyen Python dersi final projesi. Uygulama terminalde çalışır. Qwen3-4B-Instruct-2507 tabanı yerel dosyalardan NF4 olarak yüklenir ve temiz dörtlüklerle eğitilmiş Epoch 1 %75 LoRA adaptörü uygulanır.

## Kurulum ve çalıştırma

Bu teslim mevcut Windows ortamındaki Python 3.10.11 ve PyTorch 2.9.1+cu128 ile çalışır. Transformers, Accelerate, bitsandbytes ve safetensors paketleri aynı ortamda hazırdır. Paket kayıtları `requirements.txt` ve `constraints.txt` içindedir. Bu bilgisayarda kurulum komutu, paket yükseltmesi veya model indirmesi gerekmez.

PowerShell’i proje klasöründe aç:

```powershell
Set-Location 'C:\Users\Kayra\Documents\PROJELERIM\arabesk_finetune'
& '..\arabesk_ai\.venv\Scripts\python.exe' -X utf8 .\main.py
```

Başlangıcı yazıp Enter’a bas. Çıkmak için `q`. Ölçüm modunda açılış ve üretim süresiyle GPU kullanımını görmek için komuta `--olcum` ekle. Varsayılan çalıştırma yerel dosyaları kullanır ve Hugging Face çevrimdışı modunu etkinleştirir.

## Donanım ve yollar

Uygulama CUDA destekli NVIDIA GPU ve CUDA etkin PyTorch kullanır. Deney ortamı RTX 4060 Laptop GPU (8 GB VRAM), 32 GB RAM ve Windows. Ölçülen bellek, GPU’nun başka programlarca kullanılan kısmını içermez. CPU yolu bu teslimde denenmedi.

| İçerik | Konum veya ayar |
|---|---|
| Python | Kardeş `arabesk_ai/.venv/Scripts/python.exe` |
| Qwen tabanı ve tokenizer | `qlora_first.py` içindeki `MODEL`. Varsayılan yol kardeş `arabesk_ai/qwen4b_quality/models/` altındaki sabit Qwen sürüm klasörüdür. |
| Adaptör | `stanza_generation.py` içindeki `CHECKPOINTS["epoch1_75"]`, varsayılan `reports/qlora_second_filtered/checkpoint_75.pt` |
| Alıntı denetimi | `stanza_generation.py` içindeki `training_index()`, `reports/qlora_first/train.jsonl` |
| Şarkı düzeyindeki kaynak ayrımı | `data/arab_train.jsonl` ve `data/arab_dev.jsonl` |
| İlk 1.7B deneyi | `project_config.json` ve `baseline_generate.py`. Final uygulamasının model yolu `project_config.json` üzerinden okunmaz. |

Kod içindeki yollar dosyanın bulunduğu proje köküne göre hesaplanır. Mevcut iki kardeş klasör düzenini korursan yol ayarına gerek kalmaz. Yerel Qwen klasörü başka konuma taşınırsa `MODEL` yolunu ve çalıştırma komutundaki Python yolunu kontrol et.

## Klasör yapısı ve teslim listesi

- Çalıştırma için `main.py`, `stanza_generation.py`, `qlora_first.py`, `qlora_second.py`, `qlora_repeat_analysis.py`.
- Çalıştırma verileri için Epoch 1 %75 `checkpoint_75.pt`, `reports/qlora_first/train.jsonl` ve yerel Qwen model klasörü. Alıntı dizini için temiz eğitim alt kümesinden daha geniş olan ilk dörtlük dosyası kullanılır.
- Belgeler için `README.md`, `PROJEYI_ANLAMA.md`, `KOD_REHBERI.md`, `SUNUM_HAZIRLIGI.md`, `requirements.txt`, `constraints.txt`.
- Deney kanıtları için `reports/source_data_report.json`, `reports/stanza_selection/`, eğitim raporları ve `reports/terminal_son_test_utf8.txt`.
- `benchmark_stanza_selection.py` üretim ayarlarını kıyaslar. `qlora_resume_epoch2.py` eğitim geçmişine aittir. Terminal bu dosyaları çalıştırmaz. Önceki README, `reports/README_1_7B_arsiv.md` içinde saklanır.

## Bilinen sınırlılıklar

Model dil bilgisi hatası, kopuk dize ve sözcük tekrarı üretebilir. Otomatik seçim anlamı ve edebî kaliteyi ölçmez. Önceki 10 istemlik testte ilk aday 7/10, seçilmiş aday 10/10 otomatik kontrolden geçti. Küçük örneklemdeki bu sayı genel başarı garantisi değildir. Geçerli aday bulunmazsa uygulama yeniden deneme mesajı gösterir. Yerel proje dosyalarında tamamlanmış bir editör deneyi raporu bulunmadığı için metin düzeltme aşaması bu sürümde yoktur.


## Son terminal testi

Boş giriş, beş üretim ve `q` aynı süreçte denendi. Model bir kez yüklendi ve süreç 0 koduyla bitti. Açılış 50,87 sn sürdü. Beş isteğin ortalaması 28,77 sn, aralığı 12,70–49,70 sn. Üretilen 9 ham adayın ortalaması 15,97 sn. Üretimde tepe PyTorch GPU tahsisi 2.615,6 MiB, tepe rezerv 2.640 MiB. Her istekte dört dize ve istenen başlangıç korundu. Dil bilgisi veya anlam akışı için insan değerlendirmesi hâlâ gerekli. Bu süreler önceki aday kıyaslamasından farklı koşullarda ölçüldü. İlk tam puanlı adayda durmanın etkisi, aynı aday sıralamasını daha az model çağrısıyla taramasıdır.

## Web arayüzü ve tarayıcıda sesli okuma

PowerShell'de proje klasöründen başlat:

```powershell
Set-Location 'C:\Users\Kayra\Documents\PROJELERIM\arabesk_finetune'
& '..\arabesk_ai\.venv\Scripts\python.exe' -X utf8 .\web_app.py
```

[http://127.0.0.1:8000](http://127.0.0.1:8000) adresini aç. Tek worker ve reload kapalı çalışır. Model süreç başına bir kez yüklenir, GPU üretimi kilit altında yürür. main.py terminal uygulaması da kullanılabilir.

Web paketleri .web_packages klasöründedir. Mevcut Python ve PyTorch kullanılır. Gerekirse aynı ortam için web paketlerini şu komutla kur:

```powershell
& '..\arabesk_ai\.venv\Scripts\python.exe' -m pip install --target .web_packages --no-deps -r requirements-web.txt
```

Ortamda pydantic, anyio, click ve h11 zaten bulunur.

Kıta üretildikten sonra Okuma sesi listesinden Türkçe bir ses seçip Sesli oku düğmesine bas. Durdur okumayı iptal eder. Yeni okuma ve yeni üretim önceki okumayı iptal eder. Yalnız kıtanın görünen metni okunur.

Sesli okuma Web Speech API (speechSynthesis) üzerinden tarayıcıda çalışır. Uygulamanın ses için sunucuya yaptığı bir istek veya API anahtarı gereksinimi yoktur. Ses listesi açılışta ve voiceschanged olayında yenilenir. Türkçe sesler listede önce gelir. Cinsiyet bilgisi API'de standart olarak verilmediği için sesler adları ve dilleriyle gösterilir, kadın/erkek etiketi tahmin edilmez. İstediğin sesi seçebilirsin.

Ses kalitesi ve ses seçenekleri tarayıcıya ve işletim sistemine bağlıdır. Bazı tarayıcı sesleri uzaktaki bir hizmetten gelebilir ve internet gerektirebilir. Türkçe ses yoksa sistemin konuşma ayarlarından Türkçe ses ekle ve sayfayı yenile. Tarayıcı desteği yoksa açıklayıcı mesaj gösterilir. Bu sürümde MP3 oluşturma veya indirme bulunmaz.

| Dosya | Görev |
|---|---|
| web_app.py | Yerel FastAPI sunucusu, model durumu ve söz üretimi |
| generation_service.py | Web ve terminal için ortak model ve GPU kilidi |
| web/index.html, style.css, app.js | Mevcut tasarım, söz üretim düğmeleri ve güvenli metin gösterimi |
| web/speech.js | Tarayıcı sesleri, ses seçimi, okuma ve durdurma |
| requirements-web.txt | Ortak web paketleri |

Kaynaklar [SpeechSynthesis](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis), [voiceschanged](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis/voiceschanged_event), [ses bilgileri](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice).
