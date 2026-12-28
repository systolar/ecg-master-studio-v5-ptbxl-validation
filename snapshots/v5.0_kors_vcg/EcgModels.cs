using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

namespace EcgMasteryStudio
{
    public sealed class CaseConfig
    {
        public double heartRate { get; set; }
        public double prInterval { get; set; }
        public double qrsDuration { get; set; }
        public double stShift { get; set; }
        public double tAmp { get; set; }
        public double pAmp { get; set; }
        public double rAmp { get; set; }
        public double qAmp { get; set; }
        public double sAmp { get; set; }
        public double uAmp { get; set; }
        public double axisDegrees { get; set; }
        public string rhythmId { get; set; }
        public bool isAfib { get; set; }
        public bool isAflutter { get; set; }
        public bool isWpw { get; set; }
        public bool isRbbb { get; set; }
        public bool isLbbb { get; set; }
        public bool isHyperkalemia { get; set; }
        public bool isBrugada { get; set; }
        public bool isLvh { get; set; }
        public bool isPvcBigeminy { get; set; }
        public string stemiLocation { get; set; }
        public string avBlockType { get; set; } // "none", "mobitz_1", "mobitz_2", "chb"
        public double atrialRate { get; set; }  // 0 = coupled to heartRate; >0 = independent atrial clock (CHB, Flutter, Mobitz)
        public int blockRatio { get; set; }     // 4 for 4:3 Wenckebach, 3 for 3:2 Mobitz II, 2 for 2:1 Flutter
        public double prShift { get; set; }     // PR-segment deviation (e.g. -0.09 mV in Acute Pericarditis)
        public string pacerMode { get; set; }   // "none", "vvi", "ddd"
        public string leadReversal { get; set; } // "none", "la_ra", "ll_ra"
        public bool isDextrocardia { get; set; }
        public bool hasOsbornJ { get; set; }
        public bool isWellens { get; set; }
        public bool isDeWinter { get; set; }
        public bool isDigoxin { get; set; }
        public bool isPE { get; set; }
        public double serumK { get; set; }      // 0 = disabled; 4.0..8.5 mEq/L dynamic hyperkalemia modeling
        public bool isAlternans { get; set; }
        public bool isLowVoltage { get; set; }
        public bool isRvh { get; set; }

        // v4.0 Clinical, Coronary, Pacing, Pharmacology & Artifact extensions
        public string miPhase { get; set; }          // "none", "hyperacute", "acute", "evolving", "subacute", "chronic"
        public string coronaryVessel { get; set; }   // "", "lm", "prox_lad", "mid_lad", "dist_lad", "d1", "prox_lcx", "om1", "prox_rca", "dist_rca", "pda"
        public double serumCa { get; set; }          // 0 = disabled; 6.0..13.5 mg/dL
        public double artifactNoise { get; set; }    // 0..1 60Hz AC hum
        public double artifactWander { get; set; }   // 0..1 baseline wander
        public double artifactTremor { get; set; }   // 0..1 muscle tremor
        public bool highV1V2 { get; set; }           // 2nd ICS high precordial placement pseudo-Brugada
        public string pacerFailureMode { get; set; } // "none", "fail_capture", "undersense"
        public double pacerRate { get; set; }        // 70 default
        public string drugClass { get; set; }        // "none", "Ia", "Ib", "Ic", "II", "III", "IV", "digoxin"
        public bool hasPulse { get; set; }           // true by default; false for PEA, Pulseless VT, VFib, Asystole
        public bool isMat { get; set; }
        public bool isWap { get; set; }
        public bool isSinusArrhythmia { get; set; }
        public bool isPac { get; set; }
        public bool isPPulmonale { get; set; }
        public bool isPMitrale { get; set; }
        public bool isRvMi { get; set; }
        public bool isSouthAfricanFlag { get; set; }
        public bool isAslanger { get; set; }
        public bool isNstemi { get; set; }
        public bool isOldMi { get; set; }
        public bool isTca { get; set; }
        public bool isHypocalcemia { get; set; }
        public bool isHocm { get; set; }
        public bool isApicalHcm { get; set; }
        public bool isAshman { get; set; }
        public bool isSinusPause { get; set; }
        public string vcgProfileId { get; set; }

        public CaseConfig()
        {
            heartRate = 75;
            prInterval = 0.16;
            qrsDuration = 0.085;
            stShift = 0.0;
            prShift = 0.0;
            tAmp = 0.35;
            pAmp = 0.18;
            rAmp = 1.25;
            qAmp = -0.12;
            sAmp = -0.25;
            uAmp = 0.0;
            axisDegrees = 60;
            avBlockType = "none";
            atrialRate = 0;
            blockRatio = 4;
            pacerMode = "none";
            leadReversal = "none";
            serumK = 0.0;
            miPhase = "none";
            coronaryVessel = "";
            serumCa = 0.0;
            artifactNoise = 0.0;
            artifactWander = 0.0;
            artifactTremor = 0.0;
            pacerFailureMode = "none";
            pacerRate = 70.0;
            drugClass = "none";
            hasPulse = true;
        }

        public CaseConfig Clone()
        {
            return (CaseConfig)MemberwiseClone();
        }
    }

    public sealed class EcgCase
    {
        public string id { get; set; }
        public string nameEn { get; set; }
        public string nameAr { get; set; }
        public string categoryEn { get; set; }
        public string categoryAr { get; set; }
        public double heartRate { get; set; }
        public double axisDegrees { get; set; }
        public CaseConfig config { get; set; }
        public List<string> criteriaEn { get; set; }
        public List<string> criteriaAr { get; set; }
        public string pathophysiologyEn { get; set; }
        public string pathophysiologyAr { get; set; }
        public string causesEn { get; set; }
        public string causesAr { get; set; }
        public string managementEn { get; set; }
        public string managementAr { get; set; }
    }

    public sealed class CompendiumChapter
    {
        public string id { get; set; }
        public string titleAr { get; set; }
        public string titleEn { get; set; }
        public string contentHtml { get; set; }
        public string contentHtmlEn { get; set; }
    }

    public sealed class DomainStat
    {
        public int correct { get; set; }
        public int total { get; set; }
    }

    public sealed class AppSettings
    {
        public string theme { get; set; }
        public string ui_theme { get; set; }
        public string lang { get; set; }
        public string institution_mode { get; set; }
        public string sound_mode { get; set; }
        public double volume { get; set; }
        public int quiz_score { get; set; }
        public int quiz_total { get; set; }
        public int quiz_streak { get; set; }
        public int quiz_best_streak { get; set; }
        public bool consent_accepted { get; set; }
        public double ui_zoom { get; set; }
        public string last_seen_version { get; set; }
        public bool sidebar_collapsed { get; set; }
        public Dictionary<string, DomainStat> domain_stats { get; set; }
        public List<string> studied_cases { get; set; }
        public List<string> mastered_cases { get; set; }
        public int blitz_best_score { get; set; }
        public int triage_best_score { get; set; }
        public bool rating_prompted { get; set; }
        public bool seen_emergency_tutorial { get; set; }
        public bool seen_ap_tutorial { get; set; }

        public AppSettings()
        {
            theme = "light";
            ui_theme = "light";
            lang = "en";
            institution_mode = "student";
            sound_mode = "beep";
            volume = 0.25;
            ui_zoom = 1.0;
            last_seen_version = "";
            sidebar_collapsed = false;
            domain_stats = new Dictionary<string, DomainStat>();
            studied_cases = new List<string>();
            mastered_cases = new List<string>();
            blitz_best_score = 0;
            triage_best_score = 0;
            rating_prompted = false;
            seen_emergency_tutorial = false;
            seen_ap_tutorial = false;
        }

        public static AppSettings CreateDefault()
        {
            return new AppSettings
            {
                theme = "light",
                ui_theme = "light",
                lang = "en",
                institution_mode = "student",
                sound_mode = "beep",
                volume = 0.25,
                quiz_score = 0,
                quiz_total = 0,
                quiz_streak = 0,
                quiz_best_streak = 0,
                consent_accepted = true,
                ui_zoom = 1.0,
                last_seen_version = "4.0",
                sidebar_collapsed = false,
                domain_stats = new Dictionary<string, DomainStat>(),
                studied_cases = new List<string>(),
                mastered_cases = new List<string>(),
                blitz_best_score = 0,
                triage_best_score = 0,
                rating_prompted = false,
                seen_emergency_tutorial = false,
                seen_ap_tutorial = false
            };
        }
    }

    public static class EcgDataStore
    {
        public static readonly string[] Leads12 = { "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6" };
        public static readonly string[] LeadsRight = { "V3R", "V4R", "V5R", "V6R" };
        public static readonly string[] LeadsPosterior = { "V7", "V8", "V9" };

        public static string AssetsDir
        {
            get { return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Assets"); }
        }

        public static string SettingsPath
        {
            get
            {
                string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "EcgMasteryStudio");
                if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
                return Path.Combine(dir, "settings.json");
            }
        }

        public static List<EcgCase> LoadCases()
        {
            string path = Path.Combine(AssetsDir, "cases_db.json");
            if (!File.Exists(path)) return new List<EcgCase>();
            string json = File.ReadAllText(path, Encoding.UTF8);
            var ser = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };
            var raw = ser.Deserialize<List<Dictionary<string, object>>>(json);
            var result = new List<EcgCase>();
            if (raw == null) return result;

            foreach (var item in raw)
            {
                var c = new EcgCase
                {
                    id = GetStr(item, "id", ""),
                    nameEn = GetStr(item, "nameEn", ""),
                    nameAr = GetStr(item, "nameAr", ""),
                    categoryEn = GetStr(item, "categoryEn", ""),
                    categoryAr = GetStr(item, "categoryAr", ""),
                    heartRate = GetDbl(item, "heartRate", 75),
                    axisDegrees = GetDbl(item, "axisDegrees", 60),
                    criteriaEn = GetStrList(item, "criteriaEn"),
                    criteriaAr = GetStrList(item, "criteriaAr"),
                    pathophysiologyEn = GetStr(item, "pathophysiologyEn", ""),
                    pathophysiologyAr = GetStr(item, "pathophysiologyAr", ""),
                    causesEn = GetStr(item, "causesEn", ""),
                    causesAr = GetStr(item, "causesAr", ""),
                    managementEn = GetStr(item, "managementEn", ""),
                    managementAr = GetStr(item, "managementAr", ""),
                    config = ParseConfig(item.ContainsKey("config") ? item["config"] as Dictionary<string, object> : null)
                };
                if (c.config.heartRate <= 0) c.config.heartRate = c.heartRate;
                if (string.IsNullOrEmpty(c.config.vcgProfileId) && EcgVcgProfiles.HasProfile(c.id))
                    c.config.vcgProfileId = c.id;
                result.Add(c);
            }
            return result;
        }

        public static List<CompendiumChapter> LoadCompendium()
        {
            string path = Path.Combine(AssetsDir, "textbook_compendium.json");
            if (!File.Exists(path)) return new List<CompendiumChapter>();
            string json = File.ReadAllText(path, Encoding.UTF8);
            var ser = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };
            return ser.Deserialize<List<CompendiumChapter>>(json) ?? new List<CompendiumChapter>();
        }

        public static AppSettings LoadSettings()
        {
            try
            {
                string p = SettingsPath;
                if (!File.Exists(p)) return AppSettings.CreateDefault();
                var ser = new JavaScriptSerializer();
                var loaded = ser.Deserialize<AppSettings>(File.ReadAllText(p, Encoding.UTF8));
                if (loaded == null) return AppSettings.CreateDefault();
                if (loaded.last_seen_version == null) loaded.last_seen_version = "";
                if (string.IsNullOrEmpty(loaded.institution_mode) || loaded.institution_mode == "individual")
                    loaded.institution_mode = "student";
                if (loaded.domain_stats == null) loaded.domain_stats = new Dictionary<string, DomainStat>();
                if (loaded.studied_cases == null) loaded.studied_cases = new List<string>();
                if (loaded.mastered_cases == null) loaded.mastered_cases = new List<string>();
                return loaded;
            }
            catch { return AppSettings.CreateDefault(); }
        }

        public static void SaveSettings(AppSettings s)
        {
            try
            {
                var ser = new JavaScriptSerializer();
                File.WriteAllText(SettingsPath, ser.Serialize(s), Encoding.UTF8);
            }
            catch { }
        }

        public static string HtmlToFormattedText(string html)
        {
            if (string.IsNullOrEmpty(html)) return "";
            string t = html;
            t = Regex.Replace(t, @"</(h1|h2|h3|p|div|tr)>", "\r\n\r\n", RegexOptions.IgnoreCase);
            t = Regex.Replace(t, @"<(br|hr)\s*/?>", "\r\n", RegexOptions.IgnoreCase);
            t = Regex.Replace(t, @"<li[^>]*>", "\r\n  \u2022 ", RegexOptions.IgnoreCase);
            t = Regex.Replace(t, @"</t[dh]>", "   |   ", RegexOptions.IgnoreCase);
            t = Regex.Replace(t, @"<[^>]+>", "");
            t = WebUtility.HtmlDecode(t);
            t = Regex.Replace(t, @"[ \t]{2,}", " ");
            t = Regex.Replace(t, @"(\r\n){3,}", "\r\n\r\n");
            return t.Trim();
        }

        public static CaseConfig ParseConfig(Dictionary<string, object> d)
        {
            var cfg = new CaseConfig();
            if (d == null) return cfg;
            cfg.heartRate = GetDbl(d, "heartRate", 75);
            cfg.prInterval = GetDbl(d, "prInterval", 0.16);
            cfg.qrsDuration = GetDbl(d, "qrsDuration", 0.085);
            cfg.stShift = GetDbl(d, "stShift", 0.0);
            cfg.tAmp = GetDbl(d, "tAmp", 0.35);
            cfg.pAmp = GetDbl(d, "pAmp", 0.18);
            cfg.rAmp = GetDbl(d, "rAmp", 1.25);
            cfg.qAmp = GetDbl(d, "qAmp", -0.12);
            cfg.sAmp = GetDbl(d, "sAmp", -0.25);
            cfg.uAmp = GetDbl(d, "uAmp", 0.0);
            cfg.axisDegrees = GetDbl(d, "axisDegrees", 60);
            cfg.rhythmId = GetStr(d, "rhythmId", null);
            cfg.isAfib = GetBool(d, "isAfib", false);
            cfg.isAflutter = GetBool(d, "isAflutter", false);
            cfg.isWpw = GetBool(d, "isWpw", false);
            cfg.isRbbb = GetBool(d, "isRbbb", false);
            cfg.isLbbb = GetBool(d, "isLbbb", false);
            cfg.isHyperkalemia = GetBool(d, "isHyperkalemia", false);
            cfg.isBrugada = GetBool(d, "isBrugada", false);
            cfg.isLvh = GetBool(d, "isLvh", false);
            cfg.isPvcBigeminy = GetBool(d, "isPvcBigeminy", false);
            cfg.stemiLocation = GetStr(d, "stemiLocation", null);
            cfg.avBlockType = GetStr(d, "avBlockType", "none");
            cfg.atrialRate = GetDbl(d, "atrialRate", 0.0);
            cfg.blockRatio = Math.Max(2, (int)Math.Round(GetDbl(d, "blockRatio", 4.0)));
            cfg.prShift = GetDbl(d, "prShift", 0.0);
            cfg.pacerMode = GetStr(d, "pacerMode", "none");
            cfg.leadReversal = GetStr(d, "leadReversal", "none");
            cfg.isDextrocardia = GetBool(d, "isDextrocardia", false);
            cfg.hasOsbornJ = GetBool(d, "hasOsbornJ", false);
            cfg.isWellens = GetBool(d, "isWellens", false);
            cfg.isDeWinter = GetBool(d, "isDeWinter", false);
            cfg.isDigoxin = GetBool(d, "isDigoxin", false);
            cfg.isPE = GetBool(d, "isPE", false);
            cfg.serumK = GetDbl(d, "serumK", 0.0);
            cfg.isAlternans = GetBool(d, "isAlternans", false);
            cfg.isLowVoltage = GetBool(d, "isLowVoltage", false);
            cfg.isRvh = GetBool(d, "isRvh", false);
            cfg.miPhase = GetStr(d, "miPhase", "none");
            cfg.coronaryVessel = GetStr(d, "coronaryVessel", "");
            cfg.serumCa = GetDbl(d, "serumCa", 0.0);
            cfg.artifactNoise = GetDbl(d, "artifactNoise", 0.0);
            cfg.artifactWander = GetDbl(d, "artifactWander", 0.0);
            cfg.artifactTremor = GetDbl(d, "artifactTremor", 0.0);
            cfg.highV1V2 = GetBool(d, "highV1V2", false);
            cfg.pacerFailureMode = GetStr(d, "pacerFailureMode", "none");
            cfg.pacerRate = GetDbl(d, "pacerRate", 70.0);
            cfg.drugClass = GetStr(d, "drugClass", "none");
            bool defPulse = !(cfg.rhythmId == "vfib" || cfg.rhythmId == "asystole");
            cfg.hasPulse = GetBool(d, "hasPulse", defPulse);
            cfg.isMat = GetBool(d, "isMat", false);
            cfg.isWap = GetBool(d, "isWap", false);
            cfg.isSinusArrhythmia = GetBool(d, "isSinusArrhythmia", false);
            cfg.isPac = GetBool(d, "isPac", false);
            cfg.isPPulmonale = GetBool(d, "isPPulmonale", false);
            cfg.isPMitrale = GetBool(d, "isPMitrale", false);
            cfg.isRvMi = GetBool(d, "isRvMi", false);
            cfg.isSouthAfricanFlag = GetBool(d, "isSouthAfricanFlag", false);
            cfg.isAslanger = GetBool(d, "isAslanger", false);
            cfg.isNstemi = GetBool(d, "isNstemi", false);
            cfg.isOldMi = GetBool(d, "isOldMi", false);
            cfg.isTca = GetBool(d, "isTca", false);
            cfg.isHypocalcemia = GetBool(d, "isHypocalcemia", false);
            cfg.isHocm = GetBool(d, "isHocm", false);
            cfg.isApicalHcm = GetBool(d, "isApicalHcm", false);
            cfg.isAshman = GetBool(d, "isAshman", false);
            cfg.isSinusPause = GetBool(d, "isSinusPause", false);
            cfg.vcgProfileId = GetStr(d, "vcgProfileId", null);
            return cfg;
        }

        public static string SerializeScenarioJson(string title, CaseConfig cfg)
        {
            var payload = new Dictionary<string, object>();
            payload["scenarioTitle"] = title ?? "Custom Institutional Case";
            payload["generator"] = "ECG-Master Studio v4.0";
            payload["config"] = cfg ?? new CaseConfig();
            var ser = new JavaScriptSerializer();
            return ser.Serialize(payload);
        }

        public static CaseConfig DeserializeScenarioJson(string json, out string title)
        {
            title = "Imported Patient Scenario";
            var ser = new JavaScriptSerializer();
            var root = ser.Deserialize<Dictionary<string, object>>(json);
            if (root == null) return null;
            title = GetStr(root, "scenarioTitle", title);
            if (root.ContainsKey("config") && root["config"] is Dictionary<string, object>)
                return ParseConfig((Dictionary<string, object>)root["config"]);
            return ParseConfig(root);
        }

        private static string GetStr(Dictionary<string, object> d, string k, string def)
        {
            object v;
            if (d.TryGetValue(k, out v) && v != null) return v.ToString();
            return def;
        }

        private static double GetDbl(Dictionary<string, object> d, string k, double def)
        {
            object v;
            if (!d.TryGetValue(k, out v) || v == null) return def;
            try { return Convert.ToDouble(v); } catch { return def; }
        }

        private static bool GetBool(Dictionary<string, object> d, string k, bool def)
        {
            object v;
            if (!d.TryGetValue(k, out v) || v == null) return def;
            try { return Convert.ToBoolean(v); } catch { return def; }
        }

        private static List<string> GetStrList(Dictionary<string, object> d, string k)
        {
            var list = new List<string>();
            object v;
            if (!d.TryGetValue(k, out v) || v == null) return list;
            var arr = v as System.Collections.IEnumerable;
            if (arr != null)
            {
                foreach (object item in arr)
                    if (item != null) list.Add(item.ToString());
            }
            return list;
        }
    }
}

