# Viva & Concept Guide (Simple Hinglish) — BT0269

Yeh guide specially B.Tech final-year viva aur presentation ke liye likhi gayi hai, taaki tum har ek concept ko aasani se aur confidence ke saath explain kar sako.

---

## 1. ECG, P-QRS-T aur R-Peak Kya Hota Hai?

- **ECG (Electrocardiogram):** Dil (heart) jab dhadakta hai, toh uske andar chote-chote electrical signals generate hote hain. Skin par electrodes lagakar inhi signals ko record karna ECG kehlata hai.
- **Ek Heartbeat (P-QRS-T Complex):** Har ek heartbeat mein 3 main waves hoti hain:
  1. **P-wave:** Dil ke upper chambers (atria) ke contract hone ka signal.
  2. **QRS complex:** Dil ke main chambers (ventricles) ke strong contraction ka signal — ismein sabse bada, sharp spike **R-peak** hota hai.
  3. **T-wave:** Heart muscles ke relax (repolarize) hone ka signal.
- **R-Peak kyun important hai?** R-peak sabse sharp aur high-amplitude point hota hai, isliye hum `src/preprocess.py` mein pehle R-peaks detect karte hain aur fir har R-peak ke aas-paas fixed window (`-280 ms` se `+440 ms`) kaat kar ek-ek **heartbeat segment** nikaalte hain.

---

## 2. ECG Ek Biometric Kyun Hai? (Fingerprint/Face se Kya Fark Hai?)

- Har insaan ke dil ka size, orientation, muscle thickness aur electrical conduction path thoda alag hota hai — isliye P-QRS-T ki shape (morphology) har person ke liye unique hoti hai.
- **Anti-spoofing advantage:** Fingerprint ki nakal (gummy finger) ya photo se face unlock bypass ho sakta hai, lekin zinda insaan ki continuous cardiac electrical activity ko spoof karna bahut mushkil hai.
- **Liveness built-in:** ECG sirf zinda aur physically present insaan se hi mil sakta hai.

---

## 3. Temporal Drift Kya Hota Hai? (Humara Core Problem Statement)

- **Temporal Drift** ka matlab hai ki *ek hi insaan* ka ECG signal time ke saath thoda badal jaata hai.
- **Reasons:** Stress, exercise/physical activity, thakaan (fatigue), caffeine, neend, ya sensor placement mein thoda sa change.
- **Impact:** Agar model sirf ek session ke exact waveform ko ratta maar le (overfit kare), toh kuch din ya ghante baad jab user ka heart rate ya T-wave thoda shift hota hai, toh model genuine user ko bhi reject karne lagta hai!

---

## 4. CNN vs Transformer (Aur Humara Hybrid CNN-Transformer Kyun?)

- **CNN-Only (1D Convolution):**
  - CNN chote sliding filters se local waveform details (jaise QRS ki sharp slope, P/T wave width) bahut achhe se pakadta hai.
  - **Kami:** CNN ek-ek beat ko alag dekhta hai (ya sirf local window dekhta hai), usko beats ke beech ka long-range temporal relation samajh nahi aata.
- **Transformer-Only:**
  - Self-attention se sequence ke beech ke relationships pakad sakta hai.
  - **Kami:** Raw ECG waveform patches mein fine-grained local morphological detail miss ho sakti hai, aur chhote dataset par train karna mushkil hota hai.
- **CNN-LSTM:**
  - CNN beat features nikaalta hai aur LSTM unko sequentially process karta hai. Lekin LSTM step-by-step chalta hai aur attention weights jaisa direct interpretability aur global pairwise context nahi deta.
- **Proposed Hybrid CNN-Transformer:**
  1. Pehle **1D CNN** har beat se clean local morphological features nikaalta hai (**Spatial/Morphological stage**).
  2. Fir **Transformer Encoder** `N` consecutive beats ke beech **Self-Attention** lagata hai (**Temporal stage**) — taaki inter-beat rhythm aur temporal variations model ho sakein aur noisy beats ko kam weight mile!

---

## 5. Self-Attention aur Positional Encoding Kya Hai?

- **Self-Attention:** Maan lo input mein `N = 5` consecutive beats hain: `[Beat 1, Beat 2, Beat 3, Beat 4, Beat 5]`. Self-attention har beat ko poochta hai: *"Sequence ke baaki beats ke comparison mein mujhe kis beat par zyada dhyaan dena chahiye?"* Isse model har beat ko global context ke saath refine karta hai, aur **Attention Pooling** clean beats ko zyada weight aur noisy beat ko kam weight de sakta hai.
- **Positional Encoding:** Transformer saare beats ko parallel dekhta hai, usse naturally nahi pata hota ki kaunsa beat pehle aaya aur kaunsa baad mein. Isliye hum har beat embedding mein deterministic **Sinusoidal Positional Encoding** add karte hain taaki beat ka temporal order preserve rahe. (Hum ablation table mein check bhi karte hain ki `PosEnc=True` vs `PosEnc=False` se kitna fark padta hai!)

---

## 6. Beat / Sequence Embedding Kya Hota Hai?

- Classifier ke last layer se pehle model ek compact **64-dimensional L2-normalized vector** (`embedding`) nikaalta hai.
- Isko ek mathematical "cardiac signature" samjho:
  - Same person ke 2 alag recordings ki embeddings ek dusre ke paas hoti hain (Cosine Similarity close to `+1.0`).
  - Alag-alag logon ki embeddings door hoti hain.
- **Cosine Similarity:** Do unit vectors $u$ aur $v$ ke beech angle ka cosine: $\text{sim}(u, v) = u \cdot v \in [-1, 1]$. Verification aur continuous auth isi par chalta hai!
- **Softmax vs ArcFace Head:**
  - *Softmax* standard cross-entropy se classes separate karta hai.
  - *ArcFace* angular margin `m` add karta hai taaki same-subject embeddings aur tight cluster banayein, jo open-set verification aur EER kam karne mein madad karta hai.

---

## 7. Identification vs Verification

1. **Identification (1:N matching — "Yeh kaun hai?"):**
   - Test ECG ko database ke saare enrolled logon se compare karke best match batana.
   - Metric: **Rank-1 Accuracy** (top prediction sahi hai?) aur **Rank-5 Accuracy** (top-5 mein sahi user hai?).
2. **Verification (1:1 matching — "Kya yeh wahi user hai jo claim kar raha hai?"):**
   - User claim karta hai "Main Person_05 hoon"; system uske live ECG embedding ki cosine similarity `Person_05` ke enrolled template se check karta hai.
   - Agar `similarity >= threshold` -> Accept, warna Reject!

---

## 8. FAR, FRR, EER aur ROC/DET Curves

- **FAR (False Acceptance Rate):** Impostor (galat insaan) ko galti se Accept kar lena. (Security risk!)
- **FRR (False Rejection Rate):** Genuine (asli user) ko galti se Reject kar dena. (Usability problem!)
- **Threshold Tradeoff:** Threshold badhaoge toh FAR kam hoga par FRR badh jayega; threshold kam karoge toh FRR kam hoga par FAR badhega.
- **EER (Equal Error Rate):** Woh threshold jahan **FAR == FRR** ho jaata hai. Jitna kam EER (0% ke paas), utna better biometric system!
- **ROC Curve:** TPR (`1 - FRR`) vs FAR ka graph across all thresholds (AUROC `1.0` ideal hai).
- **DET Curve:** FRR vs FAR ka error tradeoff graph (lower-left corner ideal hai).

---

## 9. Random Beat Splitting Kyun Data Leakage Karta Hai? (Bahut Important Viva Question!)

- Maan lo ek recording mein 20 beats hain. Agar hum beats ko randomly shuffle karke 80% Train aur 20% Test mein daalein, toh Train aur Test dono mein **ek hi 20-second recording ke padosi beats** honge!
- Model insaan ki biometric identity seekhne ke bajaye us *ek recording ka background noise, baseline offset, ya electrode position* yaad kar lega — isse fake 99% accuracy dikhegi, jo naye din ki recording par fail ho jayegi!
- **Humara Fix (`src/dataset.py`):** Hum **strictly recording/session-wise split** use karte hain — earlier recording(s) train/val mein aur **strictly unseen later recording(s)** test mein! Jab kisi subject ki sirf 2 recordings hain, toh `rec_1` ko temporally split karke (`[train | purge_gap | val]`) use karte hain aur `rec_2` ko 100% test ke liye alag rakhte hain.

---

## 10. Continuous Authentication Kaise Kaam Karta Hai? (`src/continuous_auth.py` + `app.py`)

- Normal login sirf ek baar check karta hai; **Continuous Authentication** har 1 second par check karta rehta hai ki abhi bhi wahi user device use kar raha hai ya nahi!
- **Steps:**
  1. **Enrollment:** User ke initial ECG se average L2-normalized template vector save hota hai.
  2. **Sliding Window:** Har step par pichle `W` seconds (e.g. 6s) ke latest `N=5` beats se embedding nikaalte hain aur enrolled template se **Cosine Similarity** `sim_t` nikaalte hain.
  3. **EMA Trust Score:** Ek single noisy beat par turant logout na ho, isliye **Exponential Moving Average** lagate hain:
     $$S_t = \alpha \cdot \text{sim}_t + (1 - \alpha) \cdot S_{t-1}$$
  4. **3-State Decision:** Validation/EER operating point se threshold $\tau$ lete hain:
     - $S_t \ge \tau$ $\rightarrow$ **Authenticated**
     - $\tau - \text{margin} \le S_t < \tau$ $\rightarrow$ **Uncertain** (warning)
     - $S_t < \tau - \text{margin}$ $\rightarrow$ **Locked** (intruder detected / session locked!)
