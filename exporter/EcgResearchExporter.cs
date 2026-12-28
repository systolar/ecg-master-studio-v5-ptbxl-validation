using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using EcgMasteryStudio;

namespace EcgResearchExporter
{
    internal static class Program
    {
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string casesPath = args.Length > 0
                ? args[0]
                : Path.GetFullPath(Path.Combine(baseDir, "..", "..", "ecg-mastery-cs", "Assets", "cases_db.json"));
            string outDir = args.Length > 1
                ? args[1]
                : Path.GetFullPath(Path.Combine(baseDir, "..", "outputs", "sim_v41_baseline"));

            if (!File.Exists(casesPath))
            {
                Console.Error.WriteLine("ERROR: cases_db.json not found at: " + casesPath);
                return 1;
            }

            Directory.CreateDirectory(outDir);

            string json = File.ReadAllText(casesPath, Encoding.UTF8);
            var ser = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
            var raw = ser.Deserialize<List<Dictionary<string, object>>>(json);

            const double fs = 500.0;
            var engine = new EcgMathEngine();
            int exported = 0;

            CaseConfig afibCfg = null;

            foreach (var item in raw)
            {
                string id = item.ContainsKey("id") && item["id"] != null ? item["id"].ToString() : "";
                if (string.IsNullOrEmpty(id)) continue;

                var cfgDict = item.ContainsKey("config") ? item["config"] as Dictionary<string, object> : null;
                CaseConfig cfg = EcgDataStore.ParseConfig(cfgDict);
                if (cfg.heartRate <= 0 && item.ContainsKey("heartRate") && item["heartRate"] != null)
                {
                    cfg.heartRate = Convert.ToDouble(item["heartRate"], CultureInfo.InvariantCulture);
                }
                if (string.IsNullOrEmpty(cfg.vcgProfileId) && EcgVcgProfiles.HasProfile(id))
                {
                    cfg.vcgProfileId = id;
                }

                if (id == "afib") afibCfg = cfg;

                // Standard 10s @ 500 Hz = 5000 samples (exact match to PTB-XL records500)
                double durationSec = (id == "afib" || id == "sinus_arrhythmia" || id == "pvc_bigeminy" || id == "pac_frequent" || id == "mobitz_1" || id == "mobitz_2" || id == "av_block_3") ? 20.0 : 10.0;
                int nSamples = (int)Math.Round(durationSec * fs);
                string outCsv = Path.Combine(outDir, "sim_" + id + ".csv");

                var sb = new StringBuilder(nSamples * 115);
                sb.AppendLine("time_s,I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6");

                for (int i = 0; i < nSamples; i++)
                {
                    double t = i / fs;
                    DipoleSample s = engine.EvaluateFullDipole(t, cfg);
                    sb.Append(t.ToString("F4", CultureInfo.InvariantCulture));
                    for (int l = 0; l < 12; l++)
                    {
                        sb.Append(',');
                        sb.Append(s.Leads12[l].ToString("F6", CultureInfo.InvariantCulture));
                    }
                    sb.AppendLine();
                }

                File.WriteAllText(outCsv, sb.ToString(), Encoding.UTF8);
                exported++;
            }

            // Also export large-sample AFib RR table across 200 independent seeds (10s each, matching PTB-XL 10s records)
            // at both default preset HR and across a realistic grid of HRs (55..150 bpm) for within-patient & cohort RR analysis
            if (afibCfg != null)
            {
                var rrSb = new StringBuilder(128 * 1024);
                rrSb.AppendLine("mode,seed,target_hr,beat_idx,rr_s");

                // 1) Default preset HR, 250 independent 10s synthetic patients (~3,500+ RR intervals)
                for (int seed = 1; seed <= 250; seed++)
                {
                    var tl = new BeatTimeline(afibCfg, seed);
                    tl.EnsureEventsUpTo(12.0);
                    int bi = 0;
                    foreach (var b in tl.VentricularBeats)
                    {
                        if (b.StartTime <= 10.0)
                        {
                            rrSb.AppendFormat(CultureInfo.InvariantCulture, "default_hr,{0},{1:F1},{2},{3:F6}\n", seed, afibCfg.heartRate, bi++, b.RrInterval);
                        }
                    }
                }

                // 2) Multi-HR sweep (60, 75, 90, 105, 120, 135 bpm; 50 seeds each, 10s) for intrinsic within-patient CV/RMSSD/Poincare
                double[] hrs = { 60, 75, 90, 105, 120, 135 };
                foreach (double hr in hrs)
                {
                    var sweepCfg = new CaseConfig
                    {
                        heartRate = hr,
                        isAfib = true,
                        qrsDuration = afibCfg.qrsDuration,
                        rAmp = afibCfg.rAmp,
                        tAmp = afibCfg.tAmp,
                        axisDegrees = afibCfg.axisDegrees
                    };
                    for (int seed = 1001; seed <= 1050; seed++)
                    {
                        var tl = new BeatTimeline(sweepCfg, seed);
                        tl.EnsureEventsUpTo(12.0);
                        int bi = 0;
                        foreach (var b in tl.VentricularBeats)
                        {
                            if (b.StartTime <= 10.0)
                            {
                                rrSb.AppendFormat(CultureInfo.InvariantCulture, "hr_sweep,{0},{1:F1},{2},{3:F6}\n", seed, hr, bi++, b.RrInterval);
                            }
                        }
                    }
                }

                string rrPath = Path.Combine(outDir, "afib_rr_cohort.csv");
                File.WriteAllText(rrPath, rrSb.ToString(), Encoding.UTF8);
                Console.WriteLine("Exported large AFib RR cohort -> " + rrPath);
            }

            Console.WriteLine("Exported ALL " + exported + " cases -> " + outDir);
            return 0;
        }
    }
}
