using System;
using System.Collections.Generic;

namespace EcgMasteryStudio
{
    public sealed class BeatEvent
    {
        public int Index { get; set; }
        public double StartTime { get; set; }
        public double RrInterval { get; set; }
        public double RPeakTime { get; set; }
        public double QrsDuration { get; set; }
        public double AxisDegrees { get; set; }
        public bool IsPvc { get; set; }
        public bool IsEscape { get; set; }
        public bool IsAberrant { get; set; }
        public bool CaptureFailed { get; set; }
        public double InstantHr { get { return 60.0 / Math.Max(0.1, RrInterval); } }
    }

    public sealed class AtrialEvent
    {
        public int Index { get; set; }
        public double StartTime { get; set; }
        public double Duration { get; set; }
        public double AmpScale { get; set; }
        public bool Conducted { get; set; }
        public double PrShift { get; set; }
        public double PrEndTime { get; set; }
        public int MorphologyIdx { get; set; }
        public bool HasAtrialSpike { get; set; }
    }

    public sealed class BeatStateInfo
    {
        public int BeatIndex { get; set; }
        public double StartTime { get; set; }
        public double RrInterval { get; set; }
        public double InstantHr { get; set; }
        public double PhaseTau { get; set; }
        public bool IsRPeak { get; set; }
        public double RPeakTime { get; set; }
    }

    public sealed class DipoleSample
    {
        public double TimeSec;
        public double Dx;
        public double Dy;
        public double Dz;
        public int ElectricalPhase; // 0=Rest/Baseline, 1=Atrial P, 2=AV Delay(PR), 3=Ventricular QRS, 4=ST Plateau, 5=T Repolarization, 6=AV Block!
        public double VentricularApVm; // Normalized -90..+20 mV visual trace
        public bool SaFiring;
        public bool AvConducting;
        public bool HisPurkinjeFiring;
        public bool AvBlocked;
        public readonly double[] Leads12 = new double[12];
        public readonly double[] LeadsExt = new double[7]; // V3R, V4R, V5R, V6R, V7, V8, V9
    }

    public sealed class HemodynamicSample
    {
        public double SpO2Pleth;
        public double ArterialWave;
        public double EtCo2Wave;
        public int SysBp;
        public int DiaBp;
        public int SpO2Pct;
        public int EtCo2MmHg;
        public bool HasPulse;
    }

    /// <summary>
    /// Dual-Pacemaker & AV Conduction State-Machine Timeline:
    /// Separates SA-Node Atrial P-wave generation from AV-Node / His-Purkinje Ventricular activation.
    /// Supports real Mobitz I (Wenckebach progressive PR + dropped beat), Mobitz II (fixed PR + dropped beat),
    /// 3rd-Degree Complete Heart Block (true AV dissociation), PVC Bigeminy, AFib Gamma RR, and AFlutter.
    /// </summary>
    public sealed class BeatTimeline
    {
        private readonly CaseConfig _cfg;
        private readonly List<BeatEvent> _beats = new List<BeatEvent>();
        private readonly List<AtrialEvent> _atrial = new List<AtrialEvent>();
        private readonly Random _rng;
        private double _lastVTime;
        private double _lastATime;
        private int _atrialCycleCounter;

        public IList<BeatEvent> VentricularBeats { get { return _beats; } }
        public IList<AtrialEvent> AtrialWaves { get { return _atrial; } }

        public BeatTimeline(CaseConfig cfg, int seed = 42)
        {
            _cfg = cfg;
            _rng = new Random(seed);
            EnsureEventsUpTo(18.0);
        }

        private double SampleNormal()
        {
            double u1 = Math.Max(1e-12, 1.0 - _rng.NextDouble());
            double u2 = 1.0 - _rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        private double SampleGamma(double alpha, double beta)
        {
            double d = alpha - 1.0 / 3.0;
            double c = 1.0 / Math.Sqrt(9.0 * d);
            while (true)
            {
                double x, v;
                do
                {
                    x = SampleNormal();
                    v = 1.0 + c * x;
                } while (v <= 0.0);
                v = v * v * v;
                double u = _rng.NextDouble();
                if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v * beta;
                if (Math.Log(Math.Max(1e-12, u)) < 0.5 * x * x + d * (1.0 - v + Math.Log(v))) return d * v * beta;
            }
        }

        private string ResolveAvBlockType()
        {
            if (!string.IsNullOrEmpty(_cfg.avBlockType) && _cfg.avBlockType != "none")
                return _cfg.avBlockType;
            return "none";
        }

        public void EnsureEventsUpTo(double maxTime)
        {
            if (_cfg.rhythmId == "asystole") return;
            string avb = ResolveAvBlockType();
            double limit = maxTime + 5.0;

            if (avb == "mobitz_1" || avb == "mobitz_2")
            {
                EnsureMobitzUpTo(limit, avb == "mobitz_1");
            }
            else if (avb == "chb")
            {
                EnsureChbUpTo(limit);
            }
            else if (_cfg.isPvcBigeminy)
            {
                EnsurePvcBigeminyUpTo(limit);
            }
            else
            {
                EnsureStandardUpTo(limit);
            }
        }

        private void EnsureMobitzUpTo(double limit, bool wenckebach)
        {
            double aHr = Math.Max(40.0, Math.Min(150.0, _cfg.atrialRate > 0 ? _cfg.atrialRate : Math.Max(65.0, _cfg.heartRate * 1.25)));
            double pp = 60.0 / aHr;
            int ratio = Math.Max(3, Math.Min(6, _cfg.blockRatio > 2 ? _cfg.blockRatio : 4));
            double basePr = Math.Max(0.12, Math.Min(0.24, _cfg.prInterval > 0 ? _cfg.prInterval : 0.16));
            double qrs = _cfg.qrsDuration > 0 ? _cfg.qrsDuration : 0.09;

            while (_lastATime < limit)
            {
                int cycIdx = _atrialCycleCounter % ratio;
                bool conducted = (cycIdx < ratio - 1);
                double pr = basePr;
                if (wenckebach && conducted)
                {
                    // Decreasing increment hallmark: +95 ms then +60 ms then +40 ms -> classic R-R shortening before dropped QRS
                    double inc = cycIdx == 0 ? 0.0 : (cycIdx == 1 ? 0.095 : (cycIdx == 2 ? 0.155 : 0.195));
                    pr = basePr + inc;
                }

                double tP = _lastATime + 0.02;
                double pDur = 0.095;
                _atrial.Add(new AtrialEvent
                {
                    Index = _atrial.Count,
                    StartTime = tP,
                    Duration = pDur,
                    AmpScale = 1.0,
                    Conducted = conducted,
                    PrShift = _cfg.prShift,
                    PrEndTime = tP + pr
                });

                if (conducted)
                {
                    double qrsOnset = tP + pr;
                    double rPeak = qrsOnset + qrs * 0.42;
                    double prevR = _beats.Count > 0 ? _beats[_beats.Count - 1].RPeakTime : (rPeak - pp);
                    _beats.Add(new BeatEvent
                    {
                        Index = _beats.Count,
                        StartTime = qrsOnset,
                        RrInterval = Math.Max(0.35, rPeak - prevR),
                        RPeakTime = rPeak,
                        QrsDuration = qrs,
                        AxisDegrees = _cfg.axisDegrees
                    });
                }

                _lastATime += pp;
                _atrialCycleCounter++;
            }
        }

        private void EnsureChbUpTo(double limit)
        {
            double aHr = Math.Max(45.0, Math.Min(130.0, _cfg.atrialRate > 0 ? _cfg.atrialRate : 78.0));
            double vHr = Math.Max(25.0, Math.Min(65.0, _cfg.heartRate > 0 ? _cfg.heartRate : 38.0));
            double pp = 60.0 / aHr;
            double rr = 60.0 / vHr;
            double qrs = Math.Max(0.11, _cfg.qrsDuration > 0 ? _cfg.qrsDuration : 0.14);

            // Independent SA node atrial P-wave clock
            while (_lastATime < limit)
            {
                double tP = _lastATime + 0.03;
                _atrial.Add(new AtrialEvent
                {
                    Index = _atrial.Count,
                    StartTime = tP,
                    Duration = 0.095,
                    AmpScale = 1.0,
                    Conducted = false,
                    PrShift = _cfg.prShift,
                    PrEndTime = tP + 0.10
                });
                _lastATime += pp;
            }

            // Independent slow ventricular escape clock
            while (_lastVTime < limit)
            {
                double qrsOnset = _lastVTime + 0.18;
                double rPeak = qrsOnset + qrs * 0.44;
                _beats.Add(new BeatEvent
                {
                    Index = _beats.Count,
                    StartTime = qrsOnset,
                    RrInterval = rr,
                    RPeakTime = rPeak,
                    QrsDuration = qrs,
                    AxisDegrees = _cfg.axisDegrees,
                    IsEscape = true
                });
                _lastVTime += rr;
            }
        }

        private void EnsurePvcBigeminyUpTo(double limit)
        {
            double hr = Math.Max(40.0, Math.Min(160.0, _cfg.heartRate > 0 ? _cfg.heartRate : 76.0));
            double pp = 60.0 / hr;
            double pr = Math.Max(0.10, _cfg.prInterval > 0 ? _cfg.prInterval : 0.16);
            double qrs = _cfg.qrsDuration > 0 ? _cfg.qrsDuration : 0.085;

            while (_lastVTime < limit)
            {
                // Normal Sinus beat (with SA P-wave)
                double tP = _lastVTime + 0.02;
                double qrsOnset1 = tP + pr;
                _atrial.Add(new AtrialEvent
                {
                    Index = _atrial.Count,
                    StartTime = tP,
                    Duration = 0.095,
                    AmpScale = 1.0,
                    Conducted = true,
                    PrShift = _cfg.prShift,
                    PrEndTime = qrsOnset1
                });
                _beats.Add(new BeatEvent
                {
                    Index = _beats.Count,
                    StartTime = qrsOnset1,
                    RrInterval = pp,
                    RPeakTime = qrsOnset1 + qrs * 0.42,
                    QrsDuration = qrs,
                    AxisDegrees = _cfg.axisDegrees,
                    IsPvc = false
                });

                // Early RV PVC at ~67% of cycle (PTB-XL F1-8 median 0.677, cleanly after normal T-wave, wide bizarre QRS >= 145 ms, NO P-wave) + full compensatory pause up to 2*PP
                double qrsOnsetPvc = qrsOnset1 + pp * 0.67;
                double pvcQrs = Math.Max(0.145, qrs * 1.7);
                double pauseToNext = (2.0 * pp) - (pp * 0.67);
                _beats.Add(new BeatEvent
                {
                    Index = _beats.Count,
                    StartTime = qrsOnsetPvc,
                    RrInterval = pauseToNext,
                    RPeakTime = qrsOnsetPvc + pvcQrs * 0.45,
                    QrsDuration = pvcQrs,
                    AxisDegrees = 15.0,
                    IsPvc = true
                });

                _lastVTime += 2.0 * pp;
                _lastATime = _lastVTime;
            }
        }

        private void EnsureStandardUpTo(double limit)
        {
            double baseHr = Math.Max(28.0, Math.Min(260.0, _cfg.heartRate > 0 ? _cfg.heartRate : 75.0));
            if (_cfg.drugClass == "II" || _cfg.drugClass == "IV" || _cfg.drugClass == "digoxin")
                baseHr = Math.Max(38.0, baseHr * 0.80);
            double nominalRr = 60.0 / baseHr;
            bool isAfib = _cfg.isAfib;
            bool isFlutter = _cfg.isAflutter;
            bool isVt = _cfg.rhythmId == "vtach" || _cfg.rhythmId == "torsades";
            bool isVfib = _cfg.rhythmId == "vfib";
            bool hasP = !isAfib && !isFlutter && !isVt && !isVfib && _cfg.pAmp > 0.005;
            double qrs = _cfg.qrsDuration > 0 ? _cfg.qrsDuration : 0.085;
            if (_cfg.drugClass == "Ia" || _cfg.drugClass == "Ic") qrs = Math.Max(qrs, qrs * 1.25);

            int beatCounter = _beats.Count;
            double prevRr = nominalRr;
            while (_lastVTime < limit)
            {
                double startT = _lastVTime;
                double rr;
                int morphIdx = 0;
                bool isPacBeat = false;
                bool isPauseEscape = false;
                bool isFailCap = false;

                if (isAfib)
                {
                    const double rrMin = 0.34;
                    double deltaTarget = Math.Max(0.06, nominalRr - rrMin);
                    const double alpha = 5.0;
                    double beta = deltaTarget / alpha;
                    rr = rrMin + SampleGamma(alpha, beta);
                    // Force crisp long-short cycle periodically in Ashman demo so aberrant RBBB beat stands out
                    if (_cfg.isAshman && (beatCounter % 5 == 3)) rr = 1.08;
                    else if (_cfg.isAshman && (beatCounter % 5 == 4)) rr = 0.44;
                }
                else if (_cfg.isMat || _cfg.isWap)
                {
                    // Cycle cleanly across all 4 distinct atrial pacemaker morphologies with balanced RR multipliers (mean 1.00)
                    int[] matSeq = { 0, 1, 2, 3, 2, 0, 3, 1 };
                    morphIdx = matSeq[beatCounter % matSeq.Length];
                    double mult = morphIdx == 0 ? 0.85 : (morphIdx == 1 ? 1.15 : (morphIdx == 2 ? 0.92 : 1.08));
                    rr = nominalRr * mult;
                }
                else if (_cfg.isSinusArrhythmia)
                {
                    double breath = Math.Sin(startT * 2.0 * Math.PI * 0.22);
                    rr = nominalRr * (1.0 + 0.19 * breath);
                }
                else if (_cfg.isPac && (beatCounter % 4 == 2))
                {
                    rr = nominalRr * 0.64;
                    morphIdx = 2;
                    isPacBeat = true;
                }
                else if (_cfg.isPac && (beatCounter % 4 == 3))
                {
                    rr = nominalRr * 1.26; // Non-compensatory post-PAC pause
                }
                else if (_cfg.isSinusPause && (beatCounter % 4 == 3))
                {
                    rr = 2.35;
                    isPauseEscape = true;
                }
                else
                {
                    double respPhase = startT * 2.0 * Math.PI * 0.25;
                    double rsaJitter = (isVt || !string.IsNullOrEmpty(_cfg.pacerMode) && _cfg.pacerMode != "none") ? 0.0 : 0.015 * Math.Sin(respPhase);
                    double noiseJitter = (isVt || !string.IsNullOrEmpty(_cfg.pacerMode) && _cfg.pacerMode != "none") ? 0.0 : (_rng.NextDouble() - 0.5) * 0.006;
                    rr = nominalRr * (1.0 + rsaJitter + noiseJitter);
                }

                if (_cfg.pacerFailureMode == "fail_capture" && (beatCounter % 3 == 2))
                    isFailCap = true;

                double basePr = _cfg.prInterval;
                if (_cfg.drugClass == "II" || _cfg.drugClass == "IV" || _cfg.drugClass == "digoxin")
                    basePr = Math.Max(basePr, basePr + 0.045);
                if (isPacBeat) basePr = Math.Max(0.11, basePr - 0.025);
                else if (_cfg.isMat || _cfg.isWap) basePr = Math.Max(0.10, basePr + (morphIdx - 1.5) * 0.025);

                double pr = isVt ? 0.04 : Math.Min(Math.Max(0.06, basePr), rr * 0.44);
                double pOffset = 0.02;
                double qrsOnset = startT + pOffset + (hasP ? pr : 0.04);
                double rPeak = qrsOnset + qrs * 0.42;

                if (hasP && !isPauseEscape && !isFailCap)
                {
                    _atrial.Add(new AtrialEvent
                    {
                        Index = _atrial.Count,
                        StartTime = startT + pOffset,
                        Duration = _cfg.isPMitrale ? 0.125 : 0.095,
                        AmpScale = 1.0,
                        Conducted = true,
                        PrShift = _cfg.prShift,
                        PrEndTime = qrsOnset,
                        MorphologyIdx = morphIdx,
                        HasAtrialSpike = (_cfg.pacerMode == "ddd" || _cfg.pacerMode == "aai")
                    });
                }

                if (_cfg.rhythmId == "vtach" && _lastATime < startT + rr)
                {
                    double aRr = 60.0 / Math.Max(55.0, _cfg.atrialRate > 0 ? _cfg.atrialRate : 74.0);
                    while (_lastATime < startT + rr)
                    {
                        _atrial.Add(new AtrialEvent
                        {
                            Index = _atrial.Count,
                            StartTime = _lastATime + 0.05,
                            Duration = 0.085,
                            AmpScale = 0.55,
                            Conducted = false,
                            PrShift = 0,
                            PrEndTime = _lastATime + 0.14
                        });
                        _lastATime += aRr;
                    }
                }

                bool aberrantAshman = _cfg.isAshman && isAfib && prevRr > 0.90 && rr < 0.58;
                double beatQrs = aberrantAshman ? Math.Max(0.13, qrs) : qrs;

                _beats.Add(new BeatEvent
                {
                    Index = _beats.Count,
                    StartTime = qrsOnset,
                    RrInterval = rr,
                    RPeakTime = rPeak,
                    QrsDuration = beatQrs,
                    AxisDegrees = _cfg.axisDegrees,
                    IsEscape = isPauseEscape,
                    IsAberrant = aberrantAshman,
                    CaptureFailed = isFailCap
                });

                prevRr = rr;
                beatCounter++;
                _lastVTime = startT + rr;
            }
        }

        public BeatEvent GetVentricularBeatAt(double t, out BeatEvent nextBeat)
        {
            EnsureEventsUpTo(t + 2.0);
            nextBeat = null;
            if (_beats.Count == 0) return null;
            for (int i = _beats.Count - 1; i >= 0; i--)
            {
                // Match if t falls inside [StartTime - 0.05, StartTime + RrInterval]
                if (t >= _beats[i].StartTime - 0.04)
                {
                    if (i + 1 < _beats.Count) nextBeat = _beats[i + 1];
                    return _beats[i];
                }
            }
            if (_beats.Count > 1) nextBeat = _beats[1];
            return _beats[0];
        }

        public BeatStateInfo GetBeatStateAt(double t)
        {
            if (_cfg.rhythmId == "asystole")
                return new BeatStateInfo { BeatIndex = -1, InstantHr = 0, PhaseTau = 0, IsRPeak = false };

            EnsureEventsUpTo(t + 2.0);
            for (int i = _beats.Count - 1; i >= 0; i--)
            {
                BeatEvent b = _beats[i];
                if (t >= b.StartTime - 0.05)
                {
                    return new BeatStateInfo
                    {
                        BeatIndex = b.Index,
                        StartTime = b.StartTime,
                        RrInterval = b.RrInterval,
                        InstantHr = b.InstantHr,
                        PhaseTau = t - b.StartTime,
                        IsRPeak = (t >= b.RPeakTime - 0.028),
                        RPeakTime = b.RPeakTime
                    };
                }
            }
            return new BeatStateInfo { BeatIndex = 0, StartTime = 0, RrInterval = 0.8, InstantHr = _cfg.heartRate, PhaseTau = t, IsRPeak = false };
        }
    }

    /// <summary>
    /// True 3D Cardiac Electrical Dipole Vector + Cellular Action Potential Gradient Engine.
    /// Computes V_lead(t) = L_k · D(t) where Limb Leads obey Einthoven's Law (II = I + III)
    /// and Goldberger's Zero-Sum Law (aVR + aVL + aVF = 0) to exact floating-point precision,
    /// while 3D Precordial Projections & Transmural Injury Dipoles automatically produce
    /// R-wave progression, Septal Qs, RBBB rsR', LBBB QS+notch, and true Reciprocal ST Depression.
    /// </summary>
    public sealed class EcgMathEngine
    {
        private readonly Dictionary<string, BeatTimeline> _timelines = new Dictionary<string, BeatTimeline>();
        private static readonly double Sqrt3Half = Math.Sqrt(3.0) * 0.5;

        // 12 Anatomical Lead Projection Vectors L_k = (Lx_left, Ly_inferior, Lz_anterior)
        private static readonly double[] LeadX = {
            1.0,  0.5, -0.5, -0.75, +0.75, 0.0,
            -0.38, +0.12, +0.52, +0.94, +1.22, +1.14
        };
        private static readonly double[] LeadY = {
            0.0, Sqrt3Half, Sqrt3Half, -0.5 * Sqrt3Half, -0.5 * Sqrt3Half, Sqrt3Half,
            -0.05, +0.05, +0.20, +0.34, +0.38, +0.34
        };
        private static readonly double[] LeadZ = {
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            +0.92, +1.08, +1.02, +0.76, +0.36, -0.14
        };

        // Extended Right-Sided (V3R..V6R) & Posterior (V7..V9) 3D Anatomical Projection Vectors
        private static readonly double[] ExtLeadX = { -0.65, -0.95, -1.15, -1.08, +0.86, +0.44, +0.08 };
        private static readonly double[] ExtLeadY = { +0.18, +0.30, +0.34, +0.30, +0.26, +0.22, +0.18 };
        private static readonly double[] ExtLeadZ = { +0.96, +0.72, +0.34, -0.10, -0.68, -0.96, -1.06 };

        private static double Gauss(double x, double mu, double sigma)
        {
            double d = (x - mu) / Math.Max(1e-5, sigma);
            return Math.Exp(-0.5 * d * d);
        }

        private static string GetTimelineKey(CaseConfig cfg)
        {
            return string.Format("{0:F1}|{1:F3}|{2:F3}|{3}|{4}|{5}|{6}|{7:F1}|{8}|{9}|{10}|{11:F1}|{12}|{13}|{14}|{15}|{16}|{17}|{18}|{19}|{20}|{21}|{22}|{23:F0}|{24}",
                cfg.heartRate, cfg.prInterval, cfg.qrsDuration, cfg.isAfib ? 1 : 0, cfg.isAflutter ? 1 : 0,
                cfg.rhythmId ?? "", cfg.avBlockType ?? "", cfg.atrialRate, cfg.blockRatio, cfg.isPvcBigeminy ? 1 : 0,
                cfg.pacerMode ?? "", cfg.serumK, cfg.isAlternans ? 1 : 0, cfg.isLowVoltage ? 1 : 0, cfg.isRvh ? 1 : 0,
                cfg.isMat ? 1 : 0, cfg.isWap ? 1 : 0, cfg.isSinusArrhythmia ? 1 : 0, cfg.isPac ? 1 : 0,
                cfg.isSinusPause ? 1 : 0, cfg.isAshman ? 1 : 0, cfg.isPMitrale ? 1 : 0, cfg.pacerFailureMode ?? "",
                cfg.pacerRate, cfg.drugClass ?? "");
        }

        private BeatTimeline GetTimeline(CaseConfig cfg)
        {
            string key = GetTimelineKey(cfg);
            BeatTimeline tl;
            if (!_timelines.TryGetValue(key, out tl))
            {
                if (_timelines.Count > 16) _timelines.Clear();
                tl = new BeatTimeline(cfg, 42);
                _timelines[key] = tl;
            }
            return tl;
        }

        public static void ComputeQtcMs(CaseConfig cfg, out double qtMs, out double qtcBazettMs, out double qtcFridericiaMs)
        {
            double hr = Math.Max(30.0, Math.Min(240.0, cfg.heartRate > 0 ? cfg.heartRate : 75.0));
            if (cfg.drugClass == "II" || cfg.drugClass == "IV" || cfg.drugClass == "digoxin")
                hr = Math.Max(38.0, hr * 0.80);
            double rr = 60.0 / hr;
            double qtBase = 0.375 * Math.Pow(rr, 0.33);
            if (cfg.qrsDuration > 0.115) qtBase += (cfg.qrsDuration - 0.085) * 0.45;
            if (cfg.uAmp > 0.15) qtBase += 0.055; // Apparent QU prolongation in hypokalemia
            if (cfg.isDigoxin || cfg.drugClass == "digoxin") qtBase = Math.Max(0.24, qtBase - 0.055);
            if (cfg.drugClass == "Ia") qtBase += 0.075;
            if (cfg.drugClass == "Ib") qtBase = Math.Max(0.25, qtBase - 0.045);
            if (cfg.drugClass == "III") qtBase += 0.105;
            if (cfg.isHypocalcemia || (cfg.serumCa > 0.5 && cfg.serumCa < 8.2))
            {
                double caVal = cfg.serumCa > 0.5 ? cfg.serumCa : 6.4;
                qtBase += Math.Max(0.05, (8.6 - caVal) * 0.055);
            }
            else if (cfg.serumCa > 10.8)
            {
                qtBase = Math.Max(0.23, qtBase - (cfg.serumCa - 10.2) * 0.035);
            }
            if (cfg.rhythmId == "hypercalcemia") qtBase = 0.24;
            if (cfg.rhythmId == "torsades") qtBase = Math.Max(qtBase, 0.54);
            if (cfg.rhythmId == "long_qt") qtBase = Math.Max(qtBase, 0.50);
            qtMs = qtBase * 1000.0;
            qtcBazettMs = qtMs / Math.Sqrt(rr);
            qtcFridericiaMs = qtMs / Math.Pow(rr, 1.0 / 3.0);
        }

        public static double ComputeSmithSgarbossaRatio(CaseConfig cfg, out bool positive)
        {
            positive = false;
            if (cfg == null) return 0.0;
            // Estimate V2 S-depth and ST shift ratio for LBBB / paced ischemia teaching
            double sDepthMv = (cfg.isLbbb || cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd") ? 1.85 : Math.Max(0.5, Math.Abs(cfg.sAmp));
            double stV2 = 0.0;
            if (cfg.stemiLocation == "anterior")
                stV2 = Math.Max(0.22, Math.Abs(cfg.stShift) > 0.02 ? Math.Abs(cfg.stShift) : 0.42) * 1.04;
            else if (cfg.isLbbb || cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd")
                stV2 = 0.20;
            else
                stV2 = cfg.stShift;
            double ratio = stV2 / Math.Max(0.2, sDepthMv);
            positive = (ratio >= 0.25) || (cfg.stemiLocation == "anterior" && (cfg.isLbbb || cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd"));
            return ratio;
        }

        public HemodynamicSample EvaluateHemodynamics(double t, CaseConfig cfg, bool cprActive)
        {
            var hs = new HemodynamicSample();
            if (cfg == null) cfg = new CaseConfig();
            string rid = cfg.rhythmId ?? "";
            bool pulseless = !cfg.hasPulse || rid == "asystole" || rid == "vfib" || rid == "pea_arrest" || rid == "pulseless_vt";

            if (pulseless)
            {
                hs.HasPulse = false;
                if (cprActive)
                {
                    double phCpr = (t * (110.0 / 60.0)) % 1.0; // 110 compressions/min!
                    double cprPulse = Math.Exp(-Math.Pow((phCpr - 0.28) / 0.16, 2));
                    hs.SpO2Pleth = 0.35 * cprPulse;
                    hs.ArterialWave = 0.45 * cprPulse;
                    hs.EtCo2Wave = (Math.Sin(t * 2.0 * Math.PI * 0.17) > -0.2) ? 0.55 : 0.04;
                    hs.SysBp = 74; hs.DiaBp = 28;
                    hs.SpO2Pct = 82;
                    hs.EtCo2MmHg = 20;
                }
                else
                {
                    hs.SpO2Pleth = 0.006 * Math.Sin(t * 5.0);
                    hs.ArterialWave = 0.0;
                    hs.EtCo2Wave = 0.04;
                    hs.SysBp = 0; hs.DiaBp = 0;
                    hs.SpO2Pct = 0;
                    hs.EtCo2MmHg = 4;
                }
                return hs;
            }

            hs.HasPulse = true;
            BeatStateInfo bs = GetBeatStateAt(t, cfg);
            double ph = Math.Max(0.0, Math.Min(1.0, (t - bs.StartTime) / Math.Max(0.22, bs.RrInterval)));
            // Realistic dicrotic-notched arterial & plethysmograph pulse lagging QRS by ~0.12s
            double sysPeak = Math.Exp(-Math.Pow((ph - 0.28) / 0.10, 2));
            double dicrotic = 0.42 * Math.Exp(-Math.Pow((ph - 0.52) / 0.14, 2));
            double pWave = Math.Min(1.0, sysPeak + dicrotic);

            double hrEff = cfg.heartRate > 0 ? cfg.heartRate : 75.0;
            bool lowCo = hrEff > 155 || hrEff < 42 || cfg.isRvMi || cfg.isAlternans || cfg.isPE;
            hs.SpO2Pleth = (lowCo ? 0.65 : 0.95) * pWave;
            hs.ArterialWave = (lowCo ? 0.68 : 0.96) * pWave;

            // Normal capnography plateau waveform at ~14 breaths/min
            double bPh = (t * 0.23) % 1.0;
            double cap = bPh < 0.08 ? (bPh / 0.08) : (bPh < 0.58 ? (0.85 + 0.15 * ((bPh - 0.08) / 0.50)) : (bPh < 0.66 ? Math.Max(0.0, 1.0 - (bPh - 0.58) / 0.08) : 0.02));
            hs.EtCo2Wave = cap;

            if (cfg.isRvMi || cfg.isPE || cfg.isAlternans || hrEff > 155 || hrEff < 42)
            {
                hs.SysBp = cfg.isRvMi ? 84 : 92;
                hs.DiaBp = 56;
                hs.SpO2Pct = cfg.isPE || cfg.isMat ? 88 : 94;
            }
            else if (cfg.isLvh)
            {
                hs.SysBp = 164; hs.DiaBp = 96; hs.SpO2Pct = 98;
            }
            else
            {
                hs.SysBp = 122; hs.DiaBp = 78; hs.SpO2Pct = (cfg.isPPulmonale || cfg.isMat) ? 89 : 98;
            }
            hs.EtCo2MmHg = (cfg.isMat || cfg.isPPulmonale) ? 48 : 37;
            return hs;
        }

        public BeatStateInfo GetBeatStateAt(double t, CaseConfig cfg)
        {
            return GetTimeline(cfg).GetBeatStateAt(t);
        }

        public double EvaluateLeadIIWaveform(double t, CaseConfig cfg)
        {
            return EvaluateFullDipole(t, cfg).Leads12[1];
        }

        public double[] Get12LeadsArray(double t, CaseConfig cfg)
        {
            return EvaluateFullDipole(t, cfg).Leads12;
        }

        public DipoleSample EvaluateFullDipole(double t, CaseConfig cfg)
        {
            var s = new DipoleSample { TimeSec = t, VentricularApVm = -90.0 };

            // 1. Asystole / Cardiac Standstill
            if (cfg.rhythmId == "asystole")
            {
                double wander = 0.004 * Math.Sin(t * 1.1) + 0.003 * Math.Cos(t * 2.7);
                s.Dx = wander * 0.5; s.Dy = wander; s.Dz = 0.0;
                ProjectDipole(s, cfg);
                return s;
            }

            // 2. Ventricular Fibrillation (multi-focus chaotic reentrant rotors in 3D)
            if (cfg.rhythmId == "vfib")
            {
                s.Dx = 0.32 * Math.Sin(t * 22.0 + 0.4) + 0.24 * Math.Sin(t * 31.5 + 1.9) + 0.15 * Math.Cos(t * 43.0);
                s.Dy = 0.36 * Math.Cos(t * 24.5) + 0.25 * Math.Sin(t * 35.0 + 0.8) + 0.14 * Math.Sin(t * 47.0);
                s.Dz = 0.34 * Math.Sin(t * 27.0 + 2.3) + 0.20 * Math.Cos(t * 39.0);
                s.ElectricalPhase = 3;
                s.VentricularApVm = -40.0 + 35.0 * Math.Sin(t * 26.0);
                ProjectDipole(s, cfg);
                return s;
            }

            // 3. Torsades de Pointes (true twisting 3D sinusoidal axis rotation + spindle envelope)
            if (cfg.rhythmId == "torsades")
            {
                double hrT = Math.Max(170.0, Math.Min(260.0, cfg.heartRate > 0 ? cfg.heartRate : 220.0));
                double wQrs = 2.0 * Math.PI * (hrT / 60.0);
                double wTwist = 2.0 * Math.PI * 0.38; // Twists every ~2.6 sec
                double env = 0.55 + 0.72 * Math.Abs(Math.Sin(wTwist * t));
                double theta = t * 1.95; // Continuous 360-deg dipole rotation
                double pulse = Math.Sin(wQrs * t) + 0.35 * Math.Sin(2.0 * wQrs * t + 0.5);
                s.Dx = pulse * env * Math.Cos(theta);
                s.Dy = pulse * env * Math.Sin(theta);
                s.Dz = pulse * env * Math.Cos(theta * 0.7 + 1.1) * 0.85;
                s.ElectricalPhase = 3;
                s.HisPurkinjeFiring = Math.Abs(pulse) > 0.3;
                s.VentricularApVm = -45.0 + 55.0 * Math.Abs(Math.Sin(wQrs * t * 0.5));
                ProjectDipole(s, cfg);
                return s;
            }

            BeatTimeline tl = GetTimeline(cfg);
            tl.EnsureEventsUpTo(t + 1.0);

            // v5.0 Kors-Calibrated 3D Multi-Gaussian VCG Engine (empirically fitted on PTB-XL Folds 1-8)
            VcgProfile3D vcgProf;
            if (cfg != null && !cfg.isDextrocardia && EcgVcgProfiles.TryGet(cfg.vcgProfileId, out vcgProf))
            {
                return EvaluateCalibratedVcgDipole(t, cfg, tl, vcgProf);
            }

            double dx = 0.0, dy = 0.0, dz = 0.0;
            bool saActive = false, avActive = false, hisActive = false, avBlocked = false;
            int phase = 0;

            // 4. Continuous Atrial Fibrillation / Atrial Flutter Vector Field
            if (cfg.isAfib)
            {
                double fX = 0.025 * Math.Sin(t * 39.0) + 0.022 * Math.Sin(t * 53.0 + 1.2);
                double fY = 0.032 * Math.Sin(t * 44.0 + 0.7) + 0.025 * Math.Cos(t * 61.0);
                double fZ = 0.052 * Math.Sin(t * 48.0 + 2.1); // Fibrillatory f-waves prominent in V1 & II
                dx += fX; dy += fY; dz += fZ;
            }
            else if (cfg.isAflutter)
            {
                double aRate = _ResolveAtrialRate(cfg, 300.0);
                double period = 60.0 / aRate; // 0.20s for 300 bpm
                double ph = (t % period) / period;
                // Classic asymmetric negative sawtooth in Inferior leads (II/III/aVF) + sharp upward spike in V1
                double saw = ph < 0.78 ? (1.0 - 2.2 * (ph / 0.78)) : (-1.2 + 2.2 * ((ph - 0.78) / 0.22));
                dx += 0.03 * saw;
                dy += 0.145 * saw;
                dz -= 0.115 * saw; // Upright F-wave in V1!
            }

            // 5. Discrete SA Node Atrial Depolarization P-Waves & PR Segment Shift
            bool anyHyperK = cfg.isHyperkalemia || cfg.serumK >= 5.2;
            double kVal = cfg.serumK >= 4.0 ? cfg.serumK : (cfg.isHyperkalemia ? 6.8 : 4.2);
            double kSev = anyHyperK ? Math.Max(0.25, Math.Min(1.6, (kVal - 4.8) / 2.2)) : 0.0;
            double pFactor = cfg.pAmp;
            if (cfg.isLowVoltage) pFactor *= 0.42;
            if (anyHyperK && kVal > 5.4)
                pFactor = Math.Max(0.0, pFactor * (1.0 - (kVal - 5.4) / 2.4));
            double pXSign = cfg.isDextrocardia ? -1.0 : 1.0;

            IList<AtrialEvent> aList = tl.AtrialWaves;
            for (int i = 0; i < aList.Count; i++)
            {
                AtrialEvent ae = aList[i];
                if (ae.StartTime > t + 0.15) break;
                if (t < ae.StartTime - 0.04 || t > ae.PrEndTime + 0.24) continue;
                if ((cfg.pacerMode == "ddd" || cfg.pacerMode == "aai" || ae.HasAtrialSpike) && pFactor > 0.002)
                {
                    double spAt = t - (ae.StartTime - 0.007);
                    if (Math.Abs(spAt) < 0.014)
                    {
                        double spA = Gauss(spAt, 0.0, 0.0028);
                        dx += pXSign * 0.42 * spA;
                        dy += 0.48 * spA;
                        dz -= 0.18 * spA;
                    }
                }
                double u = (t - ae.StartTime) / Math.Max(0.05, ae.Duration);
                if (u >= -0.2 && u <= 1.25 && pFactor > 0.002)
                {
                    double pScale = (pFactor / 0.18) * ae.AmpScale;
                    if (ae.MorphologyIdx == 1)
                    {
                        // Ectopic low-atrial focus: inverted/biphasic inferior P wave
                        double ep = Gauss(u, 0.48, 0.19);
                        dx += pXSign * 0.05 * ep * pScale;
                        dy += (-0.11) * ep * pScale;
                        dz += 0.06 * ep * pScale;
                    }
                    else if (ae.MorphologyIdx == 2)
                    {
                        // Left-atrial high focus: negative in I, flat/notched in II, upright in V1
                        double ep = Gauss(u, 0.50, 0.18);
                        dx += pXSign * (-0.09) * ep * pScale;
                        dy += 0.08 * ep * pScale;
                        dz += 0.11 * ep * pScale;
                    }
                    else if (ae.MorphologyIdx == 3)
                    {
                        // Tall peaked septal atrial focus
                        double ep = Gauss(u, 0.45, 0.13);
                        dx += pXSign * 0.12 * ep * pScale;
                        dy += 0.21 * ep * pScale;
                        dz -= 0.04 * ep * pScale;
                    }
                    else
                    {
                        // Normal RA -> LA bi-atrial wave (calibrated P gain to PTB-XL Folds 1-8; enhanced for P-Pulmonale RA or P-Mitrale bifid LA!)
                        double pCal = (cfg.isPPulmonale || cfg.isPMitrale) ? 0.85 : 0.56;
                        double raGain = cfg.isPPulmonale ? 1.85 : 1.0;
                        double laGain = cfg.isPMitrale ? 1.65 : 1.0;
                        double raCenter = cfg.isPMitrale ? 0.28 : 0.35;
                        double laCenter = cfg.isPMitrale ? 0.74 : 0.65;
                        double ra = Gauss(u, raCenter, cfg.isPPulmonale ? 0.14 : 0.17) * raGain * pCal;
                        double la = Gauss(u, laCenter, cfg.isPMitrale ? 0.19 : 0.18) * laGain * pCal;
                        dx += pXSign * (0.082 * ra + 0.105 * la) * pScale;
                        dy += (0.125 * ra + 0.105 * la) * pScale;
                        dz += (0.068 * ra - 0.095 * la) * pScale;
                    }
                    if (u >= 0.15 && u <= 0.85) { saActive = true; phase = 1; }
                }

                // PR-segment delay phase & Acute Pericarditis atrial repolarization injury (PR depression + aVR PR elevation)
                if (t > ae.StartTime + ae.Duration * 0.85 && t < ae.PrEndTime + 0.01)
                {
                    if (ae.Conducted) { avActive = true; if (phase == 0) phase = 2; }
                    else if (!ae.Conducted && (_ResolveAvBlock(cfg) == "mobitz_1" || _ResolveAvBlock(cfg) == "mobitz_2"))
                    {
                        avBlocked = true;
                        phase = 6;
                    }
                    if (Math.Abs(ae.PrShift) > 0.002)
                    {
                        double prEnv = Math.Sin(Math.PI * Math.Max(0.0, Math.Min(1.0, (t - (ae.StartTime + ae.Duration * 0.85)) / Math.Max(0.02, ae.PrEndTime - ae.StartTime - ae.Duration * 0.85))));
                        dx += 0.55 * ae.PrShift * prEnv;
                        dy += 0.82 * ae.PrShift * prEnv;
                        dz += 0.38 * ae.PrShift * prEnv;
                    }
                }
            }

            // 5b. Pacemaker Undersensing (Asynchronous spikes marching blindly regardless of intrinsic beats)
            if (cfg.pacerFailureMode == "undersense" && (cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd"))
            {
                double pRate = Math.Max(40.0, Math.Min(120.0, cfg.pacerRate > 0 ? cfg.pacerRate : 65.0));
                double pPer = 60.0 / pRate;
                double modT = t % pPer;
                if (modT < 0.018 || (pPer - modT) < 0.018)
                {
                    double spDt = (modT < 0.018) ? modT : (modT - pPer);
                    double spU = Gauss(spDt, 0.0, 0.0028);
                    dx += 0.72 * spU;
                    dy += 0.68 * spU;
                    dz -= 0.45 * spU;
                }
            }

            // 6. Ventricular Depolarization (QRS) + Cellular AP Gradient Repolarization (ST-T-U) + Ischemic Injury Vector
            IList<BeatEvent> bList = tl.VentricularBeats;
            double qtcDur = _ComputeRepolSec(cfg);
            for (int i = 0; i < bList.Count; i++)
            {
                BeatEvent b = bList[i];
                double qrs = (anyHyperK && kVal > 6.2) ? Math.Max(b.QrsDuration, b.QrsDuration * (1.0 + 0.55 * (kVal - 6.2) / 2.2)) : b.QrsDuration;
                if (b.StartTime > t + 0.20) break;
                if (t < b.StartTime - 0.08 || t > b.StartTime + qrs + qtcDur + 0.30) continue;

                // Crisp Electronic Ventricular Pacemaker Spike (VVI / DDD) ~7 ms before QRS onset (even if capture failed!)
                if ((cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd") && !b.IsPvc && !b.IsEscape && cfg.pacerFailureMode != "undersense")
                {
                    double spDt = t - (b.StartTime - 0.007);
                    if (Math.Abs(spDt) < 0.015)
                    {
                        double spV = Gauss(spDt, 0.0, 0.0030) - 0.25 * Gauss(spDt - 0.004, 0.0, 0.0022);
                        dx += 0.72 * spV;
                        dy += 0.68 * spV;
                        dz -= 0.45 * spV;
                    }
                }
                if (b.CaptureFailed) continue; // Spike appeared, myocardium failed to capture -> no QRS/T!

                double beatAxis = b.AxisDegrees;
                if (cfg.isAlternans) beatAxis += ((b.Index % 2 == 1) ? -18.0 : +18.0);
                double rad = beatAxis * Math.PI / 180.0;
                double ux = Math.Cos(rad);
                double uy = Math.Sin(rad);

                double rMag = Math.Max(0.2, cfg.rAmp) / 1.25;
                if (cfg.isLvh) rMag *= 1.48;
                if (cfg.isAlternans) rMag *= ((b.Index % 2 == 1) ? 0.54 : 1.15);
                if (cfg.isLowVoltage) rMag *= 0.36;
                if (b.IsPvc || b.IsEscape) rMag *= 1.15;
                if (cfg.rhythmId == "vtach") rMag *= 1.12;
                if (cfg.rhythmId == "pea_arrest") rMag *= 0.72;

                // WPW Accessory Delta Pre-excitation Wavefront slurred upstroke just before QRS
                if (cfg.isWpw && !b.IsPvc)
                {
                    double deltaTau = (t - (b.StartTime - 0.042)) / 0.065;
                    if (deltaTau >= -0.4 && deltaTau <= 1.5)
                    {
                        double wDelta = Gauss(deltaTau, 0.52, 0.28);
                        dx += ux * 0.42 * rMag * wDelta;
                        dy += uy * 0.42 * rMag * wDelta;
                        dz += 0.25 * wDelta;
                        if (wDelta > 0.3) hisActive = true;
                    }
                }

                // Ventricular QRS 3D Activation Sequence
                double tauQ = t - b.StartTime;
                double u = tauQ / Math.Max(0.04, qrs);
                if (u >= -0.18 && u <= 1.25)
                {
                    if (u >= 0.0 && u <= 1.0)
                    {
                        hisActive = true;
                        phase = 3;
                        s.VentricularApVm = -90.0 + 110.0 * Math.Min(1.0, u * 3.5);
                    }

                    bool ectopicOrLbbb = cfg.isLbbb || b.IsPvc || cfg.rhythmId == "vtach";
                    if (cfg.isLbbb && !b.IsPvc)
                    {
                        // LBBB: Abolished septal Q + reversed R->L septum + broad notched M-shaped LV lateral-posterior wave
                        // Calibrated posterior Z-projection on PTB-XL Folds 1-8 for realistic V4-V5 precordial transition
                        double wSepRev = Gauss(u, 0.16, 0.075);
                        double wLv1 = Gauss(u, 0.42, 0.115);
                        double wLv2 = Gauss(u, 0.68, 0.115);
                        dx += (0.28 * wSepRev + ux * (0.86 * wLv1 + 0.96 * wLv2)) * rMag;
                        dy += (0.04 * wSepRev + uy * (0.86 * wLv1 + 0.96 * wLv2)) * rMag;
                        dz += (-0.22 * wSepRev - 1.12 * wLv1 - 1.38 * wLv2) * rMag;
                    }
                    else if (b.IsPvc || cfg.rhythmId == "vtach")
                    {
                        // Wide Monomorphic Ectopic Ventricular Focus with realistic 2D frontal loop sweep
                        double wEct1 = Gauss(u, 0.38, 0.13);
                        double wEct2 = Gauss(u, 0.65, 0.12);
                        double uxE1 = Math.Cos(rad - 0.18), uyE1 = Math.Sin(rad - 0.18);
                        double uxE2 = Math.Cos(rad + 0.22), uyE2 = Math.Sin(rad + 0.22);
                        dx += (1.12 * uxE1 * wEct1 + 0.85 * uxE2 * wEct2) * rMag;
                        dy += (1.12 * uyE1 * wEct1 + 0.85 * uyE2 * wEct2) * rMag;
                        dz += (0.55 * wEct1 - 0.48 * wEct2) * rMag;
                    }
                    else
                    {
                        // Normal / RBBB / STEMI / Hyperkalemia Physiological 4-Wavefront Loop
                        double qFactor = Math.Abs(cfg.qAmp) / 0.12;
                        double sFactor = Math.Abs(cfg.sAmp) / 0.25;
                        double sepAmp = 0.26 * rMag * Math.Max(0.4, Math.Min(1.5, qFactor));

                        // Wave 1: Normal L->R Anterior Septal Vector (Septal r in V1, Septal q in V5/V6/I)
                        double w1 = Gauss(u, 0.18, 0.070);
                        // Wave 2: Antero-Apical LV/RV Free Wall (attenuated in Anterior STEMI necrosis or Chronic Scar)
                        bool hasAntNec = (cfg.stemiLocation == "anterior" && cfg.miPhase != "hyperacute") || cfg.isOldMi;
                        double antFactor = hasAntNec ? 0.15 : 1.0;
                        double w2 = Gauss(u, 0.35, 0.082);
                        // Wave 3: Main LV Posterolateral Wall (Posterior STEMI leaves anterior vector unopposed -> tall V1-V2 R!)
                        double w3 = Gauss(u, 0.50, 0.090);
                        // Wave 4: Posterobasal Conus Terminal
                        double w4 = Gauss(u, 0.72, 0.082);

                        string mph = cfg.miPhase ?? "none";
                        if (hasAntNec && (mph != "hyperacute"))
                        {
                            // Pathological Anterior Q-wave directed posteriorly away from V2-V4
                            double qWeight = (mph == "chronic" || cfg.isOldMi || mph == "subacute") ? 0.92 : (mph == "evolving" ? 0.80 : 0.72);
                            double wNecQ = Gauss(u, 0.24, 0.085);
                            dz -= qWeight * wNecQ;
                            dx -= 0.16 * wNecQ;
                        }
                        if ((cfg.stemiLocation == "inferior" || cfg.isRvMi) && (mph == "evolving" || mph == "subacute" || mph == "chronic"))
                        {
                            // Inferior Pathologic Q-wave in II/III/aVF (superiorly directed -Y)
                            double wInfQ = Gauss(u, 0.24, 0.085);
                            dy -= 0.65 * wInfQ;
                        }
                        if (cfg.isHocm)
                        {
                            // Deep narrow lateral septal dagger Q-wave (accentuated L->R septal vector)
                            double wDagger = Gauss(u, 0.19, 0.048);
                            dx -= 0.75 * rMag * wDagger;
                            dy -= 0.15 * rMag * wDagger;
                            dz += 0.45 * rMag * wDagger;
                        }

                        double w1X = (cfg.isDextrocardia ? +0.52 : -0.52) * sepAmp;
                        double w1Y = -0.20 * sepAmp;
                        double w1Z = +0.52 * sepAmp;

                        // PE S1Q3T3 Initial Q3 vector (superior-leftward -> negative Q in III while Lead I stays upright)
                        if (cfg.isPE)
                        {
                            w1X += +0.38 * rMag;
                            w1Y -= 0.34 * rMag;
                        }

                        // Anatomical frontal sweep (apical inferior -> LV lateral free wall -> posterobasal terminal) opens real VCG teardrop loop
                        double ux2 = Math.Cos(rad + 0.34);
                        double uy2 = Math.Sin(rad + 0.34);
                        double ux3 = Math.Cos(rad - 0.22);
                        double uy3 = Math.Sin(rad - 0.22);

                        double w2X = (0.38 * ux2) * rMag * antFactor;
                        double w2Y = (0.38 * uy2) * rMag * antFactor;
                        double w2Z = +0.48 * rMag * antFactor;

                        double lvPostZ = (cfg.stemiLocation == "posterior") ? +0.42 : (cfg.isDextrocardia ? +0.24 : (cfg.isLvh ? -0.78 : -0.70));
                        double w3X = (1.28 * ux3) * rMag;
                        double w3Y = (1.28 * uy3) * rMag;
                        double w3Z = lvPostZ * rMag;

                        double w4Cal = 0.74;
                        double w4X = (-0.30 * ux - 0.14 * uy) * rMag * sFactor * w4Cal;
                        double w4Y = (-0.34 * uy + 0.10 * ux) * rMag * sFactor * w4Cal;
                        double w4Z = (-0.18) * rMag * sFactor * w4Cal;
                        if (cfg.isPE)
                        {
                            // Classic deep S in Lead I (S1) + mild RV terminal shift
                            w4X -= 0.65 * rMag;
                            w4Y += 0.10 * rMag;
                            w4Z += 0.32 * rMag;
                        }
                        if (cfg.isRvh)
                        {
                            w4X -= 0.28 * rMag;
                            w4Z += 0.24 * rMag;
                        }

                        dx += w1 * w1X + w2 * w2X + w3 * w3X + w4 * w4X;
                        dy += w1 * w1Y + w2 * w2Y + w3 * w3Y + w4 * w4Y;
                        dz += w1 * w1Z + w2 * w2Z + w3 * w3Z + w4 * w4Z;

                        if (cfg.isRvh)
                        {
                            double wRvh = Gauss(u, 0.46, 0.105);
                            dx += (-0.22 * rMag) * wRvh;
                            dy += (+0.12 * rMag) * wRvh;
                            dz += (+0.76 * rMag) * wRvh;
                        }

                        // RBBB Delayed Right-Anterior Terminal RV Depolarization (V1 rsR' + V6/I broad slurred S, also Ashman aberrancy)
                        if (cfg.isRbbb || b.IsAberrant)
                        {
                            double wRbbb = Gauss(u, 0.68, 0.105);
                            dx += (-0.64 * rMag) * wRbbb;
                            dy += (+0.08 * rMag) * wRbbb;
                            dz += (+0.82 * rMag) * wRbbb;
                        }

                        // TCA Toxicity Terminal Rightward-Superior Basal Shift (Tall Terminal R wave in aVR > 3mm!)
                        if (cfg.isTca)
                        {
                            double wTca = Gauss(u, 0.78, 0.095);
                            dx += (-0.72 * rMag) * wTca;
                            dy += (-0.64 * rMag) * wTca;
                            dz += (-0.15 * rMag) * wTca;
                        }

                        // AVNRT Retrograde P-wave producing subtle pseudo-r' in V1 / pseudo-s in II
                        if (cfg.rhythmId == "svt")
                        {
                            double wRet = Gauss(u, 0.94, 0.08);
                            dy -= 0.12 * wRet;
                            dz += 0.16 * wRet;
                        }

                        // Brugada Type 1 RVOT Phase-1 J-Dome Spike in V1-V2
                        if (cfg.isBrugada)
                        {
                            double wBrug = Gauss(u, 0.85, 0.11);
                            dx += (-0.24) * wBrug;
                            dz += (+0.62) * wBrug;
                        }

                        // Benign Early Repolarization J-point notch / slur
                        if (cfg.stemiLocation == "ber")
                        {
                            double wNotch = Gauss(u, 0.94, 0.045);
                            dx += 0.16 * wNotch;
                            dy += 0.22 * wNotch;
                            dz += 0.28 * wNotch;
                        }
                    }

                    // Hypothermia Osborn J-Wave ("camel-hump" positive J-point deflection in V4-V6 & inferior leads)
                    if (cfg.hasOsbornJ)
                    {
                        double wOsb = Gauss(t - (b.StartTime + qrs * 0.95), 0.0, 0.017);
                        dx += 0.36 * wOsb;
                        dy += 0.34 * wOsb;
                        dz += 0.22 * wOsb;
                    }
                }

                // 7. Repolarization: Action Potential Gradient (ST Segment + Asymmetric T Wave + U Wave + Injury Dipole)
                double repolStart = b.StartTime + qrs * 0.92;
                double tauR = t - repolStart;
                double sr = tauR / Math.Max(0.18, qtcDur);
                if (sr >= -0.05 && sr <= 1.55)
                {
                    // Update cellular AP visual Vm
                    if (sr >= 0.0 && sr <= 1.0 && phase != 3)
                    {
                        if (sr < 0.45)
                        {
                            phase = 4; // ST Plateau
                            s.VentricularApVm = 12.0 - 22.0 * (sr / 0.45);
                        }
                        else
                        {
                            phase = 5; // Phase 3 Repolarization
                            double rp = (sr - 0.45) / 0.55;
                            s.VentricularApVm = -10.0 - 80.0 * Math.Pow(rp, 1.35);
                        }
                    }

                    // Asymmetric T-wave envelope (slower upstroke, steeper downstroke; symmetric & narrow if Hyperkalemia)
                    double tEnv;
                    if (anyHyperK)
                    {
                        double kWidth = kVal >= 7.6 ? 0.15 : 0.11;
                        tEnv = Gauss(sr, 0.56, kWidth);
                    }
                    else
                    {
                        double tSig = (sr < 0.66) ? 0.165 : 0.115;
                        tEnv = Gauss(sr, 0.66, tSig);
                    }

                    // Primary T-wave dipole axis (modulated by MI Phase Evolution, Apical HCM, HyperK, Bundles, etc.)
                    string mph = cfg.miPhase ?? "none";
                    double tMag = (cfg.tAmp / 0.35) * (anyHyperK ? (1.0 + 0.50 * kSev) : 1.0);
                    if (mph == "hyperacute") tMag = Math.Max(tMag, 2.35);
                    if (cfg.isAlternans) tMag *= ((b.Index % 2 == 1) ? 0.58 : 1.12);
                    if (cfg.isLowVoltage) tMag *= 0.38;
                    if (cfg.isHypocalcemia || (cfg.serumCa > 0.5 && cfg.serumCa < 8.2))
                    {
                        // Flatten plateau first half so ST stays flat and T appears late
                        tEnv = Gauss(sr, 0.80, 0.10);
                    }
                    double tx = cfg.isDextrocardia ? -0.15 : 0.15, ty = 0.16, tz = 0.21; // PTB-XL calibrated 3D repolarization vector

                    if (cfg.isWellens)
                    {
                        // Type A Wellens: normal limb T with sharp biphasic (+ then deep -) anterior T in V2-V3
                        double wPos = Gauss(sr, 0.42, 0.11);
                        double wNeg = Gauss(sr, 0.76, 0.12);
                        dx += 0.14 * tEnv;
                        dy += 0.18 * tEnv;
                        dz += 0.36 * wPos - 0.58 * wNeg;
                    }
                    else if (cfg.isApicalHcm)
                    {
                        // Yamaguchi Apical HCM: Giant deep symmetric negative T waves (> 10mm) in V3-V6
                        dx += -0.45 * tEnv;
                        dy += -0.25 * tEnv;
                        dz += -0.78 * tEnv;
                    }
                    else if (cfg.isDeWinter)
                    {
                        // De Winter LAD equivalent: upsloping J-point STD sweeping continuously into tall symmetric anterior T + subtle aVR STE
                        double jDep = Math.Max(0.0, 1.0 - sr * 2.2) * Math.Exp(-sr * 2.4);
                        double hypT = Gauss(sr, 0.58, 0.15);
                        dx += -0.09 * jDep + 0.24 * hypT;
                        dy += -0.10 * jDep + 0.26 * hypT;
                        dz += -0.26 * jDep + 0.72 * hypT;
                    }
                    else if (cfg.isDigoxin || cfg.drugClass == "digoxin")
                    {
                        // Digoxin Effect: concave downsloping ("Salvador Dali") ST scoop + blunted T
                        double digScoop = (sr >= 0.02 && sr <= 0.68) ? Math.Sin(Math.PI * Math.Pow((sr - 0.02) / 0.66, 0.72)) : 0.0;
                        dx += -0.15 * digScoop + 0.08 * tEnv;
                        dy += -0.17 * digScoop + 0.10 * tEnv;
                        dz += -0.06 * digScoop + 0.04 * tEnv;
                    }
                    else if (cfg.isPE)
                    {
                        // McGinn-White S1Q3T3 + Anterior RV Strain T-wave inversion in III & V1-V3
                        tx = +0.26; ty = -0.32; tz = -0.48;
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else if (cfg.isLbbb || cfg.isLvh || b.IsPvc || cfg.rhythmId == "vtach")
                    {
                        // Discordant repolarization opposing main QRS vector (calibrated on PTB-XL Folds 1-8)
                        double discScale = !string.IsNullOrEmpty(cfg.stemiLocation) ? 0.55 : 1.0;
                        double dXY = cfg.isLbbb ? 0.20 : 0.26;
                        double dZ = cfg.isLbbb ? 0.42 : 0.22;
                        tx = -dXY * ux * Math.Abs(tMag) * discScale;
                        ty = -dXY * uy * Math.Abs(tMag) * discScale;
                        tz = +dZ * Math.Abs(tMag) * discScale;
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else if (cfg.isRbbb || b.IsAberrant)
                    {
                        // Right precordial T inversion V1-V3 opposing late RV activation; upright left leads
                        tx = +0.22; ty = +0.24; tz = -0.38;
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else if (cfg.isRvh)
                    {
                        // RV Strain T-wave inversion in V1-V3
                        tx = +0.20; ty = +0.16; tz = -0.44;
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else if (cfg.isBrugada)
                    {
                        tx = +0.16; ty = +0.22; tz = -0.36; // Symmetric V1-V2 inverted T
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else if (cfg.isWpw)
                    {
                        tx = -0.18 * ux; ty = -0.18 * uy; tz = +0.10;
                        dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                    }
                    else
                    {
                        if ((mph == "evolving" || mph == "subacute") && !string.IsNullOrEmpty(cfg.stemiLocation))
                        {
                            // Symmetric ischemic T-wave inversion facing the injured myocardial territory
                            if (cfg.stemiLocation == "anterior") { tx = -0.18; ty = +0.18; tz = -0.52; }
                            else if (cfg.stemiLocation == "inferior" || cfg.stemiLocation == "rv_mi") { tx = +0.24; ty = -0.46; tz = +0.08; }
                            else if (cfg.stemiLocation == "lateral") { tx = -0.46; ty = +0.26; tz = +0.08; }
                            else if (cfg.stemiLocation == "posterior") { tx = +0.14; ty = +0.18; tz = +0.44; }
                            dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                        }
                        else if (mph == "hyperacute" && !string.IsNullOrEmpty(cfg.stemiLocation))
                        {
                            double hT = Gauss(sr, 0.56, 0.16) * 2.15;
                            if (cfg.stemiLocation == "anterior") { dx += 0.25 * hT; dy += 0.10 * hT; dz += 0.72 * hT; }
                            else if (cfg.stemiLocation == "inferior" || cfg.stemiLocation == "rv_mi") { dx += -0.10 * hT; dy += 0.68 * hT; dz += 0.12 * hT; }
                            else if (cfg.stemiLocation == "lateral") { dx += 0.64 * hT; dy += -0.25 * hT; dz += 0.14 * hT; }
                            else { dx += tx * tMag * tEnv; dy += ty * tMag * tEnv; dz += tz * tMag * tEnv; }
                        }
                        else
                        {
                            tx *= tMag; ty *= tMag; tz *= tMag;
                            dx += tx * tEnv; dy += ty * tEnv; dz += tz * tEnv;
                        }
                    }

                    // Transmural / Epicardial Injury Current Vector J_inj -> Produces Convex/Concave STE & Reciprocal STD!
                    double stMag = cfg.stShift;
                    bool hasSpecialIschemia = cfg.isRvMi || cfg.isSouthAfricanFlag || cfg.isAslanger || cfg.isNstemi;
                    if (!cfg.isDigoxin && cfg.drugClass != "digoxin" && !cfg.isDeWinter && !cfg.isOldMi && mph != "chronic" &&
                        (Math.Abs(stMag) > 0.004 || !string.IsNullOrEmpty(cfg.stemiLocation) || hasSpecialIschemia || cfg.isLbbb || cfg.isLvh || cfg.isBrugada))
                    {
                        double phaseGain = (mph == "hyperacute") ? 0.38 : ((mph == "evolving") ? 0.55 : ((mph == "subacute") ? 0.18 : 1.0));
                        if (cfg.isBrugada && sr >= 0.0 && sr <= 0.72)
                        {
                            // Coved Type 1 STE strictly localized to RVOT V1-V2 (>= 2mm) descending smoothly into symmetric inverted T
                            double bEnv = Math.Max(0.0, 1.0 - sr * 1.45) * Math.Exp(-Math.Max(0.0, sr - 0.04) * 1.6);
                            dx += -0.18 * bEnv; dz += +0.52 * bEnv;
                        }
                        double jEnv = _ComputeStEnvelope(sr, cfg.stemiLocation, cfg.isBrugada) * phaseGain;
                        if (jEnv > 0.002)
                        {
                            double jx = 0, jy = 0, jz = 0;
                            string loc = cfg.stemiLocation ?? "";
                            double amp = Math.Abs(stMag) > 0.02 ? Math.Abs(stMag) : 0.40;
                            if (cfg.isRvMi || loc == "rv_mi")
                            {
                                // Proximal RCA: Inferior + Right-Anterior RV injury (+Y inferior, -X rightward, +Z anterior -> III > II & V1/V4R STE!)
                                jx = -0.34 * amp; jy = +0.86 * amp; jz = +0.62 * amp;
                            }
                            else if (cfg.isSouthAfricanFlag)
                            {
                                // D1 High-Lateral + Anterior: I, aVL, V2 STE + Deep III reciprocal STD
                                jx = +0.76 * amp; jy = -0.62 * amp; jz = +0.48 * amp;
                            }
                            else if (cfg.isAslanger)
                            {
                                // Aslanger Pattern: III STE, aVR STE, V4-V6 STD
                                jx = -0.68 * amp; jy = +0.26 * amp; jz = -0.45 * amp;
                            }
                            else if (cfg.isNstemi)
                            {
                                // Diffuse subendocardial ischemia: global STD pointing away from LV apex (-X, -Y, -Z)
                                double nAmp = Math.Abs(stMag) > 0.02 ? Math.Abs(stMag) : 0.24;
                                jx = -0.58 * nAmp; jy = -0.48 * nAmp; jz = -0.52 * nAmp;
                            }
                            else if (loc == "anterior")
                            {
                                // LAD vector: Anterior + Left-Superior (stronger leftward weight in LBBB+STEMI for concordant I/aVL Sgarbossa STE)
                                double xGain = cfg.isLbbb ? 0.56 : 0.30;
                                double yGain = cfg.isLbbb ? -0.26 : -0.32;
                                jx = +xGain * amp; jy = yGain * amp; jz = +0.96 * amp;
                            }
                            else if (loc == "inferior")
                            {
                                // RCA vector (+112 deg): III > aVF > II STE + Deep Reciprocal aVL & I STD
                                jx = -0.28 * amp; jy = +0.98 * amp; jz = -0.10 * amp;
                            }
                            else if (loc == "lateral")
                            {
                                // LCx/D1 vector: I, aVL, V5-V6 STE + Inferior II, III, aVF Reciprocal STD
                                jx = +0.92 * amp; jy = -0.58 * amp; jz = +0.12 * amp;
                            }
                            else if (loc == "posterior")
                            {
                                // True Posterior (-Z): Deep Horizontal Mirror STD in V1-V3 & STE in V7-V9!
                                jx = +0.08 * amp; jy = +0.08 * amp; jz = -1.04 * amp;
                            }
                            else if (loc == "pericarditis")
                            {
                                // Diffuse subepicardial vector -> Concave STE everywhere except aVR reciprocal STD
                                double pAmp = Math.Abs(stMag) > 0.02 ? Math.Abs(stMag) : 0.28;
                                jx = +0.48 * pAmp; jy = +0.58 * pAmp; jz = +0.34 * pAmp;
                            }
                            else if (loc == "avr_ischemia")
                            {
                                // Diffuse subendocardial injury away from LV -> diffuse STD + aVR STE
                                double aAmp = Math.Abs(stMag) > 0.02 ? Math.Abs(stMag) : 0.26;
                                jx = -0.58 * aAmp; jy = -0.52 * aAmp; jz = -0.62 * aAmp;
                            }
                            else if (loc == "ber")
                            {
                                // Benign Early Repolarization concave J-point elevation maximally V2-V5
                                double bAmp = Math.Abs(stMag) > 0.02 ? Math.Abs(stMag) : 0.18;
                                jx = +0.32 * bAmp; jy = +0.42 * bAmp; jz = +0.48 * bAmp;
                            }
                            else if (cfg.isLbbb || cfg.isLvh)
                            {
                                double sMag = cfg.isLvh ? -0.14 : -0.22;
                                jx = ux * sMag; jy = uy * sMag; jz = -sMag * 0.7;
                            }
                            else
                            {
                                // Custom Wave Lab ST shift slider (uniformly visible on Lead II / I / V4-V6)
                                jx = 0.62 * stMag; jy = 0.56 * stMag; jz = 0.42 * stMag;
                            }
                            dx += jx * jEnv; dy += jy * jEnv; dz += jz * jEnv;
                        }
                    }

                    // Purkinje / Electrolyte U-Wave (following T-wave end; Hypokalemia hallmark)
                    if (cfg.uAmp > 0.005)
                    {
                        double uEnv = Gauss(sr, 1.10, 0.14);
                        dx += 0.45 * cfg.uAmp * uEnv;
                        dy += 0.72 * cfg.uAmp * uEnv;
                        dz += 0.55 * cfg.uAmp * uEnv;
                    }
                }
            }

            // 8. Dipole-Consistent Physiological Artifacts (Baseline Wander, 5-8Hz Muscle Tremor, 60Hz AC Interference)
            if (cfg.artifactWander > 0.005)
            {
                double wand = cfg.artifactWander * (0.28 * Math.Sin(t * 2.0 * Math.PI * 0.24) + 0.12 * Math.Cos(t * 2.0 * Math.PI * 0.11));
                dx += 0.65 * wand;
                dy += 0.90 * wand;
            }
            if (cfg.artifactTremor > 0.005)
            {
                double trem = cfg.artifactTremor * (0.26 * Math.Sin(t * 2.0 * Math.PI * 5.8 + 0.3) + 0.14 * Math.Sin(t * 2.0 * Math.PI * 7.6 + 1.4));
                dx += 0.95 * trem;
                dy += 0.75 * trem;
                dz += 0.18 * trem;
            }
            if (cfg.artifactNoise > 0.005)
            {
                double hum = cfg.artifactNoise * (0.14 * Math.Sin(t * 2.0 * Math.PI * 38.0) + 0.09 * Math.Cos(t * 2.0 * Math.PI * 60.0));
                dx += hum;
                dy += hum * 0.85;
                dz += hum * 0.65;
            }

            // Tiny 6 micro-volt physiological EMG/thermal realism jitter
            double microNoise = 0.005 * Math.Sin(t * 97.3) + 0.004 * Math.Cos(t * 141.7);
            s.Dx = dx + microNoise * 0.25;
            s.Dy = dy + microNoise * 0.35;
            s.Dz = dz;
            s.SaFiring = saActive;
            s.AvConducting = avActive;
            s.HisPurkinjeFiring = hisActive;
            s.AvBlocked = avBlocked;
            s.ElectricalPhase = phase;
            ProjectDipole(s, cfg);
            return s;
        }

        private static DipoleSample EvaluateCalibratedVcgDipole(double t, CaseConfig cfg, BeatTimeline tl, VcgProfile3D prof)
        {
            var s = new DipoleSample { TimeSec = t, VentricularApVm = -90.0 };
            double dx = 0.0, dy = 0.0, dz = 0.0;
            bool saActive = false, avActive = false, hisActive = false, avBlocked = false;
            int phase = 0;

            // Continuous atrial fibrillation f-waves / atrial flutter sawtooth baseline
            if (cfg.isAfib)
            {
                dx += 0.018 * Math.Sin(t * 39.0) + 0.015 * Math.Sin(t * 53.0 + 1.2);
                dy += 0.022 * Math.Sin(t * 44.0 + 0.7) + 0.018 * Math.Cos(t * 61.0);
                dz += 0.036 * Math.Sin(t * 48.0 + 2.1);
            }
            else if (cfg.isAflutter)
            {
                double aRate = _ResolveAtrialRate(cfg, 285.0);
                double period = 60.0 / aRate;
                double ph = (t % period) / period;
                double saw = ph < 0.78 ? (1.0 - 2.2 * (ph / 0.78)) : (-1.2 + 2.2 * ((ph - 0.78) / 0.22));
                dx += 0.008 * saw;
                dy += 0.036 * saw;
                dz -= 0.028 * saw;
            }

            // Discrete Bi-Atrial P-Waves driven by Dual-Pacemaker BeatTimeline (preserves PR slider, AV blocks, PAC, CHB dissociation)
            bool anyHyperK = cfg.isHyperkalemia || cfg.serumK >= 5.2;
            double kVal = cfg.serumK >= 4.0 ? cfg.serumK : (cfg.isHyperkalemia ? 6.8 : 4.2);
            double pAmpScale = prof.RefPAmp > 0.005 ? (cfg.pAmp / prof.RefPAmp) : (cfg.pAmp / 0.18);
            if (anyHyperK && kVal > 5.4)
                pAmpScale = Math.Max(0.0, pAmpScale * (1.0 - (kVal - 5.4) / 2.4));

            if (prof.HasPWave && pAmpScale > 0.01)
            {
                IList<AtrialEvent> aList = tl.AtrialWaves;
                double rAnchorFromA = prof.RefPrSec + 0.42 * prof.RefQrsSec;
                for (int i = 0; i < aList.Count; i++)
                {
                    AtrialEvent ae = aList[i];
                    if (ae.StartTime > t + 0.25) break;
                    if (t < ae.StartTime - 0.08 || t > ae.PrEndTime + 0.25) continue;

                    for (int pw = 0; pw < prof.PWaves.Length; pw++)
                    {
                        VcgWave3D g = prof.PWaves[pw];
                        double pCenter = ae.StartTime + rAnchorFromA + g.MuSec;
                        double dtP = t - pCenter;
                        if (Math.Abs(dtP) < 4.5 * g.SigmaSec)
                        {
                            double env = Gauss(dtP, 0.0, g.SigmaSec) * pAmpScale * ae.AmpScale;
                            dx += g.Dx * env;
                            dy += g.Dy * env;
                            dz += g.Dz * env;
                            if (Math.Abs(dtP) < 1.8 * g.SigmaSec) { saActive = true; phase = 1; }
                        }
                    }
                    if (t > ae.StartTime + ae.Duration * 0.85 && t < ae.PrEndTime + 0.01)
                    {
                        if (ae.Conducted) { avActive = true; if (phase == 0) phase = 2; }
                        else if (_ResolveAvBlock(cfg) == "mobitz_1" || _ResolveAvBlock(cfg) == "mobitz_2")
                        {
                            avBlocked = true; phase = 6;
                        }
                    }
                }
            }
            else if (!prof.HasPWave && _ResolveAvBlock(cfg) == "chb" && cfg.pAmp > 0.005)
            {
                // Independent dissociated SA-node bi-atrial P waves marching through 3rd-Degree Complete Heart Block
                IList<AtrialEvent> aList = tl.AtrialWaves;
                double pScaleChb = cfg.pAmp / 0.18;
                for (int i = 0; i < aList.Count; i++)
                {
                    AtrialEvent ae = aList[i];
                    if (ae.StartTime > t + 0.15) break;
                    if (t < ae.StartTime - 0.04 || t > ae.StartTime + ae.Duration + 0.08) continue;
                    double uP = (t - ae.StartTime) / Math.Max(0.05, ae.Duration);
                    if (uP >= -0.2 && uP <= 1.25)
                    {
                        double ra = Gauss(uP, 0.35, 0.17) * 0.50;
                        double la = Gauss(uP, 0.65, 0.18) * 0.50;
                        dx += (0.082 * ra + 0.105 * la) * pScaleChb * ae.AmpScale;
                        dy += (0.125 * ra + 0.105 * la) * pScaleChb * ae.AmpScale;
                        dz += (0.068 * ra - 0.095 * la) * pScaleChb * ae.AmpScale;
                        if (uP >= 0.15 && uP <= 0.85) { saActive = true; phase = 1; }
                    }
                }
            }

            // Ventricular QRS (4-wavefront 3D VCG loop) + ST-T (2-wavefront 3D repolarization)
            IList<BeatEvent> bList = tl.VentricularBeats;
            double qtcDur = _ComputeRepolSec(cfg);
            double repolScale = Math.Max(0.55, Math.Min(1.85, qtcDur / Math.Max(0.15, prof.RefRepolSec)));
            double rScale = Math.Max(0.15, Math.Min(3.0, cfg.rAmp / Math.Max(0.20, prof.RefRAmp)));
            double tScale = Math.Max(0.15, Math.Min(3.0, Math.Abs(cfg.tAmp) / Math.Max(0.10, Math.Abs(prof.RefTAmp))));
            double dSt = cfg.stShift - prof.RefStShift;

            for (int i = 0; i < bList.Count; i++)
            {
                BeatEvent b = bList[i];
                if (b.StartTime > t + 0.25) break;
                if (t < b.RPeakTime - 0.20 || t > b.RPeakTime + 0.55 * repolScale) continue;

                // Electronic pacemaker spike (VVI / DDD) - calibrated crisp bipolar stimulus amplitude
                if ((cfg.pacerMode == "vvi" || cfg.pacerMode == "ddd") && !b.IsPvc && !b.IsEscape && cfg.pacerFailureMode != "undersense")
                {
                    double spDt = t - (b.StartTime - 0.007);
                    if (Math.Abs(spDt) < 0.010)
                    {
                        double spV = Gauss(spDt, 0.0, 0.0014) - 0.25 * Gauss(spDt - 0.0025, 0.0, 0.0012);
                        dx += 0.12 * spV; dy += 0.15 * spV; dz -= 0.09 * spV;
                    }
                }
                if (b.CaptureFailed) continue;

                double qrsScale = Math.Max(0.45, Math.Min(2.4, b.QrsDuration / Math.Max(0.04, prof.RefQrsSec)));
                double dRad = (b.AxisDegrees - prof.RefAxisDeg) * Math.PI / 180.0;
                double cosA = Math.Cos(dRad), sinA = Math.Sin(dRad);
                double dt = t - b.RPeakTime;

                if (b.IsPvc && cfg.isPvcBigeminy)
                {
                    // Classic RV free-wall wide ectopic PVC alternating beat in Bigeminy (LBBB-like deep QS in V1-V2, tall wide notched R in I/II/V5-V6, discordant T)
                    double u = (t - b.StartTime) / Math.Max(0.08, b.QrsDuration);
                    if (u >= -0.1 && u <= 1.2)
                    {
                        double w1 = Gauss(u, 0.36, 0.13), w2 = Gauss(u, 0.66, 0.13);
                        double radP = b.AxisDegrees * Math.PI / 180.0;
                        dx += Math.Cos(radP - 0.15) * 0.50 * w1 + Math.Cos(radP + 0.18) * 0.44 * w2;
                        dy += Math.Sin(radP - 0.15) * 0.50 * w1 + Math.Sin(radP + 0.18) * 0.44 * w2;
                        dz += -0.62 * w1 - 0.48 * w2;
                        hisActive = true; phase = 3;
                        s.VentricularApVm = -90.0 + 110.0 * Math.Min(1.0, Math.Max(0.0, u * 3.0));
                    }
                    double srP = (t - (b.StartTime + b.QrsDuration * 0.90)) / Math.Max(0.20, qtcDur);
                    if (srP >= 0.0 && srP <= 1.3)
                    {
                        double tEnvP = Gauss(srP, 0.62, 0.16);
                        double radP = b.AxisDegrees * Math.PI / 180.0;
                        dx += -0.14 * Math.Cos(radP) * tEnvP;
                        dy += -0.14 * Math.Sin(radP) * tEnvP;
                        dz += +0.26 * tEnvP;
                    }
                    continue;
                }

                // 4-Wavefront 3D QRS Loop
                double dtQ = dt / qrsScale;
                for (int w = 0; w < prof.QrsWaves.Length; w++)
                {
                    VcgWave3D g = prof.QrsWaves[w];
                    double d = dtQ - g.MuSec;
                    if (Math.Abs(d) < 4.5 * g.SigmaSec)
                    {
                        double env = Gauss(d, 0.0, g.SigmaSec) * rScale;
                        double rx = g.Dx * cosA - g.Dy * sinA;
                        double ry = g.Dx * sinA + g.Dy * cosA;
                        dx += rx * env;
                        dy += ry * env;
                        dz += g.Dz * env;
                    }
                }
                if (dt >= -0.05 * qrsScale && dt <= 0.06 * qrsScale)
                {
                    hisActive = true; phase = 3;
                    double upFrac = Math.Max(0.0, Math.Min(1.0, (dt + 0.045 * qrsScale) / (0.04 * qrsScale)));
                    s.VentricularApVm = -90.0 + 110.0 * upFrac;
                }

                // 2-Wavefront 3D ST-T Repolarization Complex
                double dtT = dt / repolScale;
                for (int w = 0; w < prof.SttWaves.Length; w++)
                {
                    VcgWave3D g = prof.SttWaves[w];
                    double d = dtT - g.MuSec;
                    if (Math.Abs(d) < 4.5 * g.SigmaSec)
                    {
                        double env = Gauss(d, 0.0, g.SigmaSec) * tScale;
                        double rx = g.Dx * cosA - g.Dy * sinA;
                        double ry = g.Dx * sinA + g.Dy * cosA;
                        dx += rx * env;
                        dy += ry * env;
                        dz += g.Dz * env;
                    }
                }
                if (dt > 0.06 * qrsScale && dt <= 0.38 * repolScale && phase != 3)
                {
                    double frac = (dt - 0.06 * qrsScale) / Math.Max(0.10, 0.32 * repolScale);
                    phase = frac < 0.42 ? 4 : 5;
                    s.VentricularApVm = frac < 0.42 ? (12.0 - 22.0 * (frac / 0.42)) : (-10.0 - 80.0 * Math.Pow((frac - 0.42) / 0.58, 1.35));
                }

                // Interactive user ST-shift modulation (zero when unchanged from preset)
                if (Math.Abs(dSt) > 0.005 && dt > 0.03 && dt < 0.28 * repolScale)
                {
                    double stEnv = Gauss(dt / repolScale, 0.12, 0.055);
                    dx += 0.45 * dSt * stEnv;
                    dy += 0.65 * dSt * stEnv;
                    dz += 0.35 * dSt * stEnv;
                }
            }

            // Artifacts & subtle 4uV thermal noise
            if (cfg.artifactWander > 0.005)
            {
                double wand = cfg.artifactWander * (0.28 * Math.Sin(t * 2.0 * Math.PI * 0.24) + 0.12 * Math.Cos(t * 2.0 * Math.PI * 0.11));
                dx += 0.65 * wand; dy += 0.90 * wand;
            }
            if (cfg.artifactTremor > 0.005)
            {
                double trem = cfg.artifactTremor * (0.26 * Math.Sin(t * 2.0 * Math.PI * 5.8 + 0.3) + 0.14 * Math.Sin(t * 2.0 * Math.PI * 7.6 + 1.4));
                dx += 0.95 * trem; dy += 0.75 * trem; dz += 0.18 * trem;
            }
            if (cfg.artifactNoise > 0.005)
            {
                double hum = cfg.artifactNoise * (0.14 * Math.Sin(t * 2.0 * Math.PI * 38.0) + 0.09 * Math.Cos(t * 2.0 * Math.PI * 60.0));
                dx += hum; dy += hum * 0.85; dz += hum * 0.65;
            }

            double microNoise = 0.003 * Math.Sin(t * 97.3) + 0.002 * Math.Cos(t * 141.7);
            s.Dx = dx + microNoise * 0.25;
            s.Dy = dy + microNoise * 0.35;
            s.Dz = dz;
            s.SaFiring = saActive;
            s.AvConducting = avActive;
            s.HisPurkinjeFiring = hisActive;
            s.AvBlocked = avBlocked;
            s.ElectricalPhase = phase;
            ProjectDipole(s, cfg, true);
            return s;
        }

        private static double _ResolveAtrialRate(CaseConfig cfg, double def)
        {
            return cfg.atrialRate > 0 ? cfg.atrialRate : def;
        }

        private static string _ResolveAvBlock(CaseConfig cfg)
        {
            return cfg.avBlockType ?? "none";
        }

        private static double _ComputeRepolSec(CaseConfig cfg)
        {
            double hr = Math.Max(30.0, Math.Min(240.0, cfg.heartRate > 0 ? cfg.heartRate : 75.0));
            if (cfg.drugClass == "II" || cfg.drugClass == "IV" || cfg.drugClass == "digoxin")
                hr = Math.Max(38.0, hr * 0.80);
            double rr = 60.0 / hr;
            double repol = Math.Max(0.22, Math.Min(0.48, 0.35 * Math.Pow(rr, 0.35)));
            if (cfg.isDigoxin || cfg.drugClass == "digoxin") repol = Math.Max(0.18, repol - 0.055);
            if (cfg.drugClass == "Ia") repol += 0.070;
            if (cfg.drugClass == "Ib") repol = Math.Max(0.19, repol - 0.045);
            if (cfg.drugClass == "III") repol += 0.100;
            if (cfg.isHypocalcemia || (cfg.serumCa > 0.5 && cfg.serumCa < 8.2))
            {
                double caVal = cfg.serumCa > 0.5 ? cfg.serumCa : 6.4;
                repol += Math.Max(0.05, (8.6 - caVal) * 0.055);
            }
            else if (cfg.serumCa > 10.8)
            {
                repol = Math.Max(0.17, repol - (cfg.serumCa - 10.2) * 0.032);
            }
            if (cfg.rhythmId == "hypercalcemia") repol = 0.17;
            if (cfg.rhythmId == "long_qt") repol = Math.Max(repol, 0.48);
            return repol;
        }

        private static double _ComputeStEnvelope(double sr, string stemiLocation, bool isBrugada)
        {
            if (isBrugada || sr < 0.0 || sr > 0.90) return 0.0;
            if (stemiLocation == "pericarditis" || stemiLocation == "ber")
            {
                // Concave ("saddle-shaped") ST elevation rising toward T peak
                double up = Math.Min(1.0, sr / 0.12);
                double sag = 0.55 + 0.45 * Math.Sin(Math.PI * Math.Min(1.0, sr / 0.72));
                double decay = sr > 0.65 ? Math.Exp(-Math.Pow((sr - 0.65) / 0.15, 2)) : 1.0;
                return up * sag * decay;
            }
            if (!string.IsNullOrEmpty(stemiLocation))
            {
                // Convex / Tombstone transmural plateau merging smoothly with hyperacute T
                double onset = Math.Min(1.0, sr / 0.06);
                double dome = sr < 0.60 ? (1.0 - 0.18 * (sr / 0.60)) : Math.Max(0.0, 0.82 * Math.Exp(-Math.Pow((sr - 0.60) / 0.16, 2)));
                return onset * dome;
            }
            // Flat / horizontal ST shift
            double edge = Math.Min(1.0, sr / 0.08);
            double fade = sr > 0.55 ? Math.Exp(-Math.Pow((sr - 0.55) / 0.14, 2)) : 1.0;
            return edge * fade;
        }

        private static readonly double[] DextroChestAtten = { 1.15, 0.84, 0.60, 0.44, 0.30, 0.22 };
        private static readonly double[] DextroLeadX = { -0.88, -0.28, +0.25, +0.68, +0.96, +1.12 };

        private static void ProjectDipole(DipoleSample s, CaseConfig cfg, bool useKors = false)
        {
            double[] lx = useKors ? EcgVcgProfiles.KorsLeadX : LeadX;
            double[] ly = useKors ? EcgVcgProfiles.KorsLeadY : LeadY;
            double[] lz = useKors ? EcgVcgProfiles.KorsLeadZ : LeadZ;

            for (int k = 0; k < 12; k++)
            {
                if (cfg != null && cfg.isDextrocardia && k >= 6)
                {
                    int ci = k - 6;
                    s.Leads12[k] = (DextroLeadX[ci] * s.Dx + ly[k] * s.Dy + lz[k] * s.Dz) * DextroChestAtten[ci];
                }
                else
                {
                    s.Leads12[k] = lx[k] * s.Dx + ly[k] * s.Dy + lz[k] * s.Dz;
                }
            }

            // Compute Extended Right-Sided (V3R..V6R) & Posterior (V7..V9) 3D Projections
            for (int e = 0; e < 7; e++)
            {
                s.LeadsExt[e] = ExtLeadX[e] * s.Dx + ExtLeadY[e] * s.Dy + ExtLeadZ[e] * s.Dz;
            }

            // High V1/V2 precordial lead placement (2nd ICS -> pseudo-Brugada / rSr' shift)
            if (cfg != null && cfg.highV1V2)
            {
                s.Leads12[6] = lx[6] * s.Dx + (ly[6] - 0.42) * s.Dy + (lz[6] * 0.72) * s.Dz;
                s.Leads12[7] = lx[7] * s.Dx + (ly[7] - 0.36) * s.Dy + (lz[7] * 0.78) * s.Dz;
            }

            if (cfg != null && cfg.leadReversal == "la_ra")
            {
                // Exact Left/Right Arm Electrode Swap (Precordials V1-V6 invariant because WCT = (RA+LA+LL)/3 is unchanged!)
                double i0 = s.Leads12[0], ii0 = s.Leads12[1], iii0 = s.Leads12[2];
                double avr0 = s.Leads12[3], avl0 = s.Leads12[4];
                s.Leads12[0] = -i0;   // I' = RA - LA = -I
                s.Leads12[1] = iii0;  // II' = LL - LA = III
                s.Leads12[2] = ii0;   // III' = LL - RA = II  => I' + III' = -I + II = III = II' (Einthoven exact!)
                s.Leads12[3] = avl0;  // aVR' = aVL
                s.Leads12[4] = avr0;  // aVL' = aVR
            }
            else if (cfg != null && cfg.leadReversal == "ll_ra")
            {
                double i0 = s.Leads12[0], ii0 = s.Leads12[1], iii0 = s.Leads12[2];
                double avr0 = s.Leads12[3], avf0 = s.Leads12[5];
                s.Leads12[0] = -iii0; // I' = LA - LL = -III
                s.Leads12[1] = -ii0;  // II' = RA - LL = -II
                s.Leads12[2] = -i0;   // III' = RA - LA = -I
                s.Leads12[3] = avf0;  // aVR' = aVF
                s.Leads12[5] = avr0;  // aVF' = aVR
            }
            else if (cfg != null && cfg.leadReversal == "la_ll")
            {
                double i0 = s.Leads12[0], ii0 = s.Leads12[1], iii0 = s.Leads12[2];
                double avl0 = s.Leads12[4], avf0 = s.Leads12[5];
                s.Leads12[0] = ii0;   // I' = LL - RA = II
                s.Leads12[1] = i0;    // II' = LA - RA = I
                s.Leads12[2] = -iii0; // III' = LA - LL = -III  => I' + III' = II - III = I = II' (Einthoven exact!)
                s.Leads12[4] = avf0;  // aVL' = aVF
                s.Leads12[5] = avl0;  // aVF' = aVL
            }
        }
    }
}
