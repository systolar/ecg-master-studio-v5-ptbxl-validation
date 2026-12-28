using System;
using System.Collections.Generic;

namespace EcgMasteryStudio
{
    /// <summary>
    /// Single physiological 3D Gaussian dipole wavefront in vectorcardiographic space (Dx, Dy, Dz).
    /// </summary>
    public struct VcgWave3D
    {
        public readonly double MuSec;
        public readonly double SigmaSec;
        public readonly double Dx;
        public readonly double Dy;
        public readonly double Dz;

        public VcgWave3D(double muSec, double sigmaSec, double dx, double dy, double dz)
        {
            MuSec = muSec; SigmaSec = sigmaSec; Dx = dx; Dy = dy; Dz = dz;
        }
    }

    /// <summary>
    /// Compact 10-Gaussian (2 Bi-Atrial P + 5 QRS + 3 ST-T) parametric 3D VCG profile calibrated on PTB-XL Folds 1-8.
    /// Supports dynamic interactive scaling of HR/QTc, PR, QRS duration, frontal axis, R/T/P amplitude, and ST shift.
    /// </summary>
    public sealed class VcgProfile3D
    {
        public readonly string Id;
        public readonly VcgWave3D[] PWaves;
        public readonly VcgWave3D[] QrsWaves;
        public readonly VcgWave3D[] SttWaves;
        public readonly double RefQrsSec;
        public readonly double RefAxisDeg;
        public readonly double RefRAmp;
        public readonly double RefTAmp;
        public readonly double RefPAmp;
        public readonly double RefPrSec;
        public readonly double RefRepolSec;
        public readonly double RefStShift;

        public bool HasPWave { get { return PWaves != null && PWaves.Length > 0; } }

        public VcgProfile3D(string id, VcgWave3D[] pWaves, VcgWave3D[] qrsWaves, VcgWave3D[] sttWaves,
            double refQrs, double refAxis, double refR, double refT, double refP, double refPr, double refRepol, double refSt)
        {
            Id = id; PWaves = pWaves; QrsWaves = qrsWaves; SttWaves = sttWaves;
            RefQrsSec = refQrs; RefAxisDeg = refAxis; RefRAmp = refR; RefTAmp = refT;
            RefPAmp = refP; RefPrSec = refPr; RefRepolSec = refRepol; RefStShift = refSt;
        }
    }

    /// <summary>
    /// Kors-style empirically calibrated 3D torso volume-conductor projection matrix (exact Einthoven/Goldberger limb leads
    /// + PTB-XL Folds 1-8 calibrated precordial V1-V6 transfer vectors) and 35 validated 3D VCG profiles (v5.0).
    /// </summary>
    public static class EcgVcgProfiles
    {
        private static readonly double Sqrt3Half = Math.Sqrt(3.0) * 0.5;

        public static readonly double[] KorsLeadX = {
            1.0, 0.5, -0.5, -0.75, +0.75, 0.0,
            -1.30801, -1.08629, -0.39538, +0.70713, +1.29116, +1.14695
        };
        public static readonly double[] KorsLeadY = {
            0.0, Sqrt3Half, Sqrt3Half, -0.5 * Sqrt3Half, -0.5 * Sqrt3Half, Sqrt3Half,
            -0.22614, +0.03318, +0.56690, +0.96195, +0.86206, +0.58909
        };
        public static readonly double[] KorsLeadZ = {
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            +0.47720, +1.04505, +1.08000, +0.63557, +0.15027, -0.07113
        };

        private static readonly Dictionary<string, VcgProfile3D> _profiles = new Dictionary<string, VcgProfile3D>(StringComparer.OrdinalIgnoreCase);

        public static bool HasProfile(string id)
        {
            return !string.IsNullOrEmpty(id) && _profiles.ContainsKey(id);
        }

        public static bool TryGet(string id, out VcgProfile3D profile)
        {
            if (string.IsNullOrEmpty(id)) { profile = null; return false; }
            return _profiles.TryGetValue(id, out profile);
        }

        private static void Register(VcgProfile3D p) { _profiles[p.Id] = p; }

        static EcgVcgProfiles()
        {
            // nsr <- PTB-XL PURE_NORM (Folds 1-8 fit r=0.9875)
            Register(new VcgProfile3D("nsr",
                new VcgWave3D[] { new VcgWave3D(-0.13925, 0.02548, 0.02468, 0.02590, -0.00360), new VcgWave3D(-0.07066, 0.03219, -0.00486, -0.03167, -0.03880) },
                new VcgWave3D[] { new VcgWave3D(-0.01681, 0.00914, -0.07414, -0.02098, 0.21193), new VcgWave3D(0.00170, 0.00551, 0.07030, 0.21309, -0.17075), new VcgWave3D(-0.00174, 0.01031, 0.63412, 0.33872, 0.56404), new VcgWave3D(0.01451, 0.00679, -0.04260, -0.02994, -0.47370), new VcgWave3D(0.01873, 0.01313, -0.01572, -0.02868, -0.34003) },
                new VcgWave3D[] { new VcgWave3D(0.06592, 0.03706, -0.01062, -0.02716, 0.00733), new VcgWave3D(0.19753, 0.05627, 0.01655, -0.01641, 0.14917), new VcgWave3D(0.25444, 0.03857, 0.11367, 0.09416, 0.26786) },
                0.0850, 40.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.32371, 0.0000));
            // sinus_bradycardia <- PTB-XL SBRAD (Folds 1-8 fit r=0.9792)
            Register(new VcgProfile3D("sinus_bradycardia",
                new VcgWave3D[] { new VcgWave3D(-0.14255, 0.02625, 0.02607, 0.02898, 0.00572), new VcgWave3D(-0.08815, 0.03045, -0.00060, -0.02654, -0.03574) },
                new VcgWave3D[] { new VcgWave3D(-0.01465, 0.00950, 0.27130, 0.12337, 0.53480), new VcgWave3D(0.00068, 0.00831, 0.66337, 0.46573, 0.26567), new VcgWave3D(-0.01975, 0.00975, -0.17767, -0.07693, -0.13688), new VcgWave3D(0.01543, 0.00649, 0.00378, -0.00713, -0.43610), new VcgWave3D(0.02169, 0.01248, -0.00792, -0.03836, -0.30188) },
                new VcgWave3D[] { new VcgWave3D(0.10665, 0.04011, -0.01096, -0.00959, 0.03973), new VcgWave3D(0.23417, 0.05447, 0.02748, 0.00951, 0.17704), new VcgWave3D(0.29470, 0.03820, 0.12687, 0.10469, 0.28276) },
                0.0850, 55.00, 1.2000, 0.3200, 0.1600, 0.1700, 0.38411, 0.0000));
            // sinus_tachycardia <- PTB-XL STACH (Folds 1-8 fit r=0.9863)
            Register(new VcgProfile3D("sinus_tachycardia",
                new VcgWave3D[] { new VcgWave3D(-0.22500, 0.03084, -0.01724, -0.02775, 0.00324), new VcgWave3D(-0.13514, 0.01557, 0.00861, 0.04089, -0.00117) },
                new VcgWave3D[] { new VcgWave3D(-0.05537, 0.03600, -0.01482, -0.06547, -0.04086), new VcgWave3D(0.00383, 0.01235, 0.87406, 0.81517, 0.08880), new VcgWave3D(-0.00596, 0.01356, -0.10195, -0.19476, 0.45208), new VcgWave3D(0.01277, 0.00843, -0.51385, -0.38923, -0.81223), new VcgWave3D(0.02345, 0.01725, -0.04839, -0.06619, -0.17018) },
                new VcgWave3D[] { new VcgWave3D(0.09655, 0.07398, -0.02329, -0.06856, 0.03425), new VcgWave3D(0.19446, 0.03661, 0.08044, 0.04231, 0.28289), new VcgWave3D(0.31751, 0.04138, -0.01738, -0.02878, -0.00359) },
                0.0800, 65.00, 1.3000, 0.3800, 0.2200, 0.1300, 0.28132, 0.0000));
            // sinus_arrhythmia <- PTB-XL SARRH (Folds 1-8 fit r=0.9857)
            Register(new VcgProfile3D("sinus_arrhythmia",
                new VcgWave3D[] { new VcgWave3D(-0.13733, 0.02058, 0.02135, 0.02498, -0.01568), new VcgWave3D(-0.06697, 0.02038, -0.00580, -0.03582, -0.05013) },
                new VcgWave3D[] { new VcgWave3D(-0.01039, 0.01237, -0.20595, -0.20228, 0.40667), new VcgWave3D(0.00234, 0.00656, 0.26485, 0.32915, -0.03848), new VcgWave3D(-0.00522, 0.01032, 0.62207, 0.55145, -0.00469), new VcgWave3D(0.01534, 0.00860, -0.03325, -0.04710, -0.72354), new VcgWave3D(0.03654, 0.01228, -0.01470, -0.03318, -0.08963) },
                new VcgWave3D[] { new VcgWave3D(0.09267, 0.03297, -0.00426, -0.02900, 0.03934), new VcgWave3D(0.20832, 0.04341, 0.04469, -0.00353, 0.22095), new VcgWave3D(0.26030, 0.03508, 0.11923, 0.10319, 0.24942) },
                0.0850, 58.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.32523, 0.0000));
            // afib <- PTB-XL AFIB (Folds 1-8 fit r=0.9855)
            Register(new VcgProfile3D("afib",
                new VcgWave3D[] {  },
                new VcgWave3D[] { new VcgWave3D(-0.01373, 0.00891, 0.11339, 0.04769, 0.33288), new VcgWave3D(0.01470, 0.00848, -0.02405, -0.07524, -0.66248), new VcgWave3D(-0.08000, 0.01400, -0.00820, -0.00995, -0.03358), new VcgWave3D(-0.00083, 0.00903, 0.46825, 0.28095, -0.53345), new VcgWave3D(0.03007, 0.01191, -0.00474, -0.00390, -0.14970) },
                new VcgWave3D[] { new VcgWave3D(0.05781, 0.03831, -0.03253, -0.03108, -0.02467), new VcgWave3D(0.19922, 0.04964, 0.18297, 0.16536, 0.36137), new VcgWave3D(0.19000, 0.05008, -0.18675, -0.16949, -0.22837) },
                0.0850, 45.00, 1.2500, 0.2500, 0.0000, 0.0000, 0.30252, -0.0500));
            // aflutter <- PTB-XL AFLT (Folds 1-8 fit r=0.9494)
            Register(new VcgProfile3D("aflutter",
                new VcgWave3D[] {  },
                new VcgWave3D[] { new VcgWave3D(-0.06773, 0.01315, -0.02720, 0.03131, -0.06015), new VcgWave3D(-0.00005, 0.00852, 0.54330, 0.15191, -0.28381), new VcgWave3D(-0.01419, 0.00804, 0.15271, 0.03818, 0.51652), new VcgWave3D(0.01784, 0.00803, -0.08632, -0.05977, -0.75661), new VcgWave3D(0.03528, 0.01235, -0.02328, -0.04694, -0.20764) },
                new VcgWave3D[] { new VcgWave3D(0.07162, 0.03250, -0.04646, -0.07598, -0.04016), new VcgWave3D(0.18474, 0.05077, 0.01707, 0.02535, 0.13420), new VcgWave3D(0.27721, 0.03910, -0.00379, -0.04538, -0.03346) },
                0.0850, 60.00, 1.2500, 0.2500, 0.0000, 0.1400, 0.26995, 0.0000));
            // svt_avnrt <- PTB-XL SVT_ALL (Folds 1-8 fit r=0.9422)
            Register(new VcgProfile3D("svt_avnrt",
                new VcgWave3D[] {  },
                new VcgWave3D[] { new VcgWave3D(-0.02891, 0.01222, 0.02158, 0.02392, 0.12908), new VcgWave3D(0.00038, 0.00742, 0.52150, 0.22030, -0.20606), new VcgWave3D(-0.01213, 0.00748, 0.16882, 0.11500, 0.42238), new VcgWave3D(0.01628, 0.00951, -0.01721, -0.06411, -0.73591), new VcgWave3D(0.04362, 0.01262, -0.01335, -0.02839, -0.02400) },
                new VcgWave3D[] { new VcgWave3D(0.09578, 0.03413, -0.01329, -0.01687, 0.01867), new VcgWave3D(0.17651, 0.04248, 0.01950, 0.01737, 0.15566), new VcgWave3D(0.30000, 0.07240, 0.03519, -0.00147, 0.05469) },
                0.0750, 65.00, 1.1500, 0.2500, 0.0000, 0.0000, 0.25280, -0.0500));
            // pac_frequent <- PTB-XL PAC (Folds 1-8 fit r=0.9927)
            Register(new VcgProfile3D("pac_frequent",
                new VcgWave3D[] { new VcgWave3D(-0.14104, 0.03653, 0.01918, 0.04157, 0.00734), new VcgWave3D(-0.09288, 0.03755, 0.00000, -0.04144, -0.01843) },
                new VcgWave3D[] { new VcgWave3D(-0.01530, 0.00980, -0.07314, -0.01886, 0.04962), new VcgWave3D(0.00191, 0.00709, 0.53448, 0.24292, 0.80717), new VcgWave3D(-0.00927, 0.00854, 0.33616, 0.15610, 0.51842), new VcgWave3D(0.00837, 0.01200, 0.06841, -0.20069, -0.74903), new VcgWave3D(0.02953, 0.01466, -0.01782, -0.02286, -0.10556) },
                new VcgWave3D[] { new VcgWave3D(0.07542, 0.04121, -0.02435, -0.02898, 0.00769), new VcgWave3D(0.19302, 0.04798, -0.18574, -0.18416, -0.36210), new VcgWave3D(0.20460, 0.05423, 0.20364, 0.20226, 0.54661) },
                0.0850, 60.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.31375, 0.0000));
            // av_block_1 <- PTB-XL 1AVB (Folds 1-8 fit r=0.9883)
            Register(new VcgProfile3D("av_block_1",
                new VcgWave3D[] { new VcgWave3D(-0.20424, 0.03244, 0.01592, 0.02327, -0.00244), new VcgWave3D(-0.12780, 0.04000, 0.00022, -0.04828, -0.03360) },
                new VcgWave3D[] { new VcgWave3D(-0.06099, 0.01338, -0.00862, -0.02946, -0.02045), new VcgWave3D(-0.00038, 0.00955, 0.61234, 0.17941, -0.11200), new VcgWave3D(-0.01607, 0.00582, 0.08517, 0.03377, 0.25670), new VcgWave3D(0.01266, 0.00918, -0.02903, -0.16271, -0.45381), new VcgWave3D(0.02385, 0.01292, 0.00614, 0.00215, -0.25512) },
                new VcgWave3D[] { new VcgWave3D(0.05065, 0.03625, -0.02643, -0.03515, 0.00113), new VcgWave3D(0.18013, 0.05230, -0.01992, -0.01321, 0.09376), new VcgWave3D(0.24520, 0.04081, 0.04746, 0.05169, 0.17428) },
                0.0850, 60.00, 1.2500, 0.3500, 0.1800, 0.2800, 0.33162, 0.0000));
            // mobitz_1 <- PTB-XL 2AVB (Folds 1-8 fit r=0.9365)
            Register(new VcgProfile3D("mobitz_1",
                new VcgWave3D[] { new VcgWave3D(-0.17897, 0.02290, 0.00933, -0.02737, 0.02534), new VcgWave3D(-0.12328, 0.02194, 0.00683, -0.03167, 0.01875) },
                new VcgWave3D[] { new VcgWave3D(0.00058, 0.01094, 0.52979, 0.40201, 0.08500), new VcgWave3D(0.00783, 0.00551, -0.10626, 0.07010, 0.15596), new VcgWave3D(-0.02014, 0.01248, 0.02082, 0.05539, 0.13461), new VcgWave3D(0.00105, 0.00550, 0.09183, -0.27522, 0.03035), new VcgWave3D(0.01272, 0.00746, -0.23378, -0.19481, -0.65107) },
                new VcgWave3D[] { new VcgWave3D(0.06376, 0.05609, -0.03541, -0.07164, -0.06995), new VcgWave3D(0.17315, 0.05823, -0.11745, -0.05279, -0.11377), new VcgWave3D(0.19000, 0.08996, 0.11450, 0.05037, 0.19484) },
                0.0850, 55.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.35634, 0.0000));
            // av_block_3 <- PTB-XL 3AVB (Folds 1-8 fit r=0.9110)
            Register(new VcgProfile3D("av_block_3",
                new VcgWave3D[] {  },
                new VcgWave3D[] { new VcgWave3D(-0.11500, 0.03600, -0.00132, -0.03211, -0.07592), new VcgWave3D(-0.01660, 0.00642, 0.02725, -0.00663, 0.28992), new VcgWave3D(0.01485, 0.01082, 0.02321, -0.02411, -0.70903), new VcgWave3D(-0.00001, 0.00918, 0.76102, -0.01035, 0.53138), new VcgWave3D(0.09115, 0.01266, -0.01011, -0.01031, 0.03427) },
                new VcgWave3D[] { new VcgWave3D(0.05514, 0.03499, -0.01298, -0.00842, -0.13336), new VcgWave3D(0.19321, 0.07919, -0.06173, -0.01145, -0.17049), new VcgWave3D(0.26196, 0.06689, 0.03177, -0.00704, 0.19352) },
                0.1400, -40.00, 1.1000, 0.4000, 0.2000, 0.2000, 0.41067, 0.0000));
            // rbbb <- PTB-XL CRBBB_PURE (Folds 1-8 fit r=0.9732)
            Register(new VcgProfile3D("rbbb",
                new VcgWave3D[] { new VcgWave3D(-0.15495, 0.02993, 0.01325, 0.01231, -0.02203), new VcgWave3D(-0.07422, 0.04000, -0.00067, -0.03429, -0.03539) },
                new VcgWave3D[] { new VcgWave3D(0.01138, 0.00714, -0.15798, -0.09657, -0.26214), new VcgWave3D(-0.02627, 0.00887, -0.05994, -0.02869, -0.17029), new VcgWave3D(-0.01803, 0.01166, 0.04701, 0.01990, 0.33291), new VcgWave3D(0.00167, 0.00895, 0.63333, 0.05187, 1.10552), new VcgWave3D(0.04716, 0.02556, -0.27602, 0.02236, -0.30381) },
                new VcgWave3D[] { new VcgWave3D(0.04149, 0.01730, -0.00043, -0.01469, 0.30432), new VcgWave3D(0.18072, 0.06550, 0.01736, -0.04318, -0.07292), new VcgWave3D(0.25742, 0.04829, 0.10399, 0.01032, 0.07707) },
                0.1350, 30.00, 1.3000, -0.2500, 0.1800, 0.1600, 0.32836, -0.0400));
            // lbbb <- PTB-XL CLBBB (Folds 1-8 fit r=0.9926)
            Register(new VcgProfile3D("lbbb",
                new VcgWave3D[] { new VcgWave3D(-0.10906, 0.02378, 0.00891, -0.04311, -0.03856), new VcgWave3D(-0.18490, 0.03109, 0.01273, 0.02399, -0.00729) },
                new VcgWave3D[] { new VcgWave3D(-0.11051, 0.01304, -0.00990, 0.02369, 0.01835), new VcgWave3D(-0.03649, 0.01603, 0.00363, 0.12556, 0.69733), new VcgWave3D(-0.04379, 0.01484, -0.07410, -0.09957, -0.08164), new VcgWave3D(-0.00347, 0.02530, 0.57926, 0.02818, -2.06103), new VcgWave3D(0.07941, 0.03151, -0.07840, -0.02042, 0.07359) },
                new VcgWave3D[] { new VcgWave3D(0.04070, 0.02165, 0.43971, -0.49480, -0.15441), new VcgWave3D(0.18915, 0.05312, -0.14810, 0.01014, 0.35631), new VcgWave3D(0.25933, 0.03819, -0.07399, 0.08994, 0.37938) },
                0.1450, -15.00, 1.4000, -0.3500, 0.1800, 0.1700, 0.32371, 0.0500));
            // lafb <- PTB-XL LAFB_PURE (Folds 1-8 fit r=0.9851)
            Register(new VcgProfile3D("lafb",
                new VcgWave3D[] { new VcgWave3D(-0.15034, 0.03503, 0.02168, 0.03955, 0.00224), new VcgWave3D(-0.09795, 0.03775, -0.00527, -0.03716, -0.03435) },
                new VcgWave3D[] { new VcgWave3D(-0.02529, 0.01076, -0.09330, 0.15264, -0.03506), new VcgWave3D(0.00076, 0.00574, -0.08392, -0.11193, -0.35722), new VcgWave3D(-0.00655, 0.00550, -0.03734, 0.03615, -0.33082), new VcgWave3D(-0.00688, 0.01407, 0.50721, 0.08481, 0.74125), new VcgWave3D(0.00525, 0.01675, 0.08127, -0.71378, -0.67709) },
                new VcgWave3D[] { new VcgWave3D(0.04000, 0.03806, -0.02754, -0.03331, -0.01496), new VcgWave3D(0.17580, 0.05583, -0.02674, 0.02364, 0.07899), new VcgWave3D(0.23972, 0.04031, 0.05282, 0.04397, 0.18418) },
                0.0980, -52.00, 1.2500, 0.3200, 0.1800, 0.1600, 0.32523, 0.0000));
            // lpfb <- PTB-XL LPFB (Folds 1-8 fit r=0.9752)
            Register(new VcgProfile3D("lpfb",
                new VcgWave3D[] { new VcgWave3D(-0.14807, 0.03515, 0.00214, 0.01866, -0.02385), new VcgWave3D(-0.08213, 0.04000, -0.00160, -0.03585, -0.02078) },
                new VcgWave3D[] { new VcgWave3D(-0.00763, 0.01392, 0.39318, -0.14319, 1.06237), new VcgWave3D(0.00265, 0.01754, -0.57011, 0.04799, -1.04697), new VcgWave3D(0.04404, 0.01273, -0.13480, 0.02735, -0.06129), new VcgWave3D(-0.00234, 0.01128, 0.16237, 0.50277, -0.18075), new VcgWave3D(0.06526, 0.02406, -0.05460, -0.01482, -0.06778) },
                new VcgWave3D[] { new VcgWave3D(0.13947, 0.04914, 0.02091, -0.05574, 0.01993), new VcgWave3D(0.24500, 0.04953, 0.13105, -0.06223, 0.06104), new VcgWave3D(0.26355, 0.04915, -0.04639, 0.05888, 0.03145) },
                0.0980, 118.00, 1.2500, 0.3000, 0.1800, 0.1600, 0.32221, 0.0000));
            // bifascicular_block <- PTB-XL BIFASC (Folds 1-8 fit r=0.9863)
            Register(new VcgProfile3D("bifascicular_block",
                new VcgWave3D[] { new VcgWave3D(-0.17229, 0.03349, 0.01403, 0.01240, -0.00764), new VcgWave3D(-0.09225, 0.03464, -0.00256, -0.01797, -0.03126) },
                new VcgWave3D[] { new VcgWave3D(-0.02501, 0.01445, -0.10083, 0.18838, -0.21350), new VcgWave3D(-0.02080, 0.01130, 0.20653, -0.17203, 0.41564), new VcgWave3D(-0.00192, 0.01212, 0.48260, -0.95687, 0.94805), new VcgWave3D(0.01769, 0.01245, 0.07823, -0.52120, 0.11629), new VcgWave3D(0.10023, 0.03600, -0.01417, 0.02321, -0.07252) },
                new VcgWave3D[] { new VcgWave3D(0.04025, 0.02254, -0.24522, -0.08978, -0.06129), new VcgWave3D(0.23053, 0.04652, 0.02604, 0.10086, -0.11450), new VcgWave3D(0.27167, 0.03997, 0.08041, 0.00183, 0.12791) },
                0.1350, -62.00, 1.2500, 0.3500, 0.1800, 0.1700, 0.33500, 0.0000));
            // trifascicular_block <- PTB-XL TRIFASC (Folds 1-8 fit r=0.9692)
            Register(new VcgProfile3D("trifascicular_block",
                new VcgWave3D[] { new VcgWave3D(-0.11499, 0.02131, -0.01164, -0.02952, -0.01169), new VcgWave3D(-0.16390, 0.02138, 0.00277, -0.02530, -0.00633) },
                new VcgWave3D[] { new VcgWave3D(-0.06085, 0.01172, 0.01110, -0.06633, -0.00942), new VcgWave3D(0.01876, 0.01614, -0.14553, -0.19920, -0.24725), new VcgWave3D(-0.02097, 0.00622, 0.05573, -0.12898, 0.30805), new VcgWave3D(0.00002, 0.01947, 0.34653, -0.65833, 1.00971), new VcgWave3D(0.08406, 0.02411, 0.34226, 0.11662, 0.00695) },
                new VcgWave3D[] { new VcgWave3D(0.07380, 0.02941, -0.46313, -0.10943, -0.13900), new VcgWave3D(0.25509, 0.07342, 0.02418, 0.18289, -0.25934), new VcgWave3D(0.30812, 0.05048, 0.00492, -0.13286, 0.26364) },
                0.1400, -65.00, 1.2500, 0.3500, 0.1800, 0.2500, 0.35418, 0.0000));
            // wpw <- PTB-XL WPW (Folds 1-8 fit r=0.9860)
            Register(new VcgProfile3D("wpw",
                new VcgWave3D[] { new VcgWave3D(-0.21960, 0.02190, -0.00907, -0.00251, -0.05242), new VcgWave3D(-0.13435, 0.02279, 0.02086, 0.03325, -0.02778) },
                new VcgWave3D[] { new VcgWave3D(-0.08557, 0.01293, 0.00858, -0.02181, -0.03233), new VcgWave3D(-0.00662, 0.02369, 0.39297, -0.31594, 0.99458), new VcgWave3D(0.00157, 0.01040, 1.01212, -0.01455, 1.05711), new VcgWave3D(0.01280, 0.01340, -0.19356, -0.01946, -0.83857), new VcgWave3D(0.13008, 0.01329, -0.03150, 0.00394, -0.03526) },
                new VcgWave3D[] { new VcgWave3D(0.06317, 0.03581, -0.06500, 0.00872, -0.10025), new VcgWave3D(0.21066, 0.04626, -0.08264, 0.09483, -0.02138), new VcgWave3D(0.25451, 0.03331, 0.06782, 0.05846, 0.20169) },
                0.1300, 30.00, 1.3500, 0.3000, 0.1800, 0.0900, 0.31929, -0.0500));
            // lvh_strain <- PTB-XL LVH (Folds 1-8 fit r=0.9958)
            Register(new VcgProfile3D("lvh_strain",
                new VcgWave3D[] { new VcgWave3D(-0.14861, 0.02973, 0.02188, 0.03057, -0.00625), new VcgWave3D(-0.08946, 0.04000, 0.00128, -0.02929, -0.02584) },
                new VcgWave3D[] { new VcgWave3D(-0.00268, 0.01120, 0.97520, 0.56944, 0.42915), new VcgWave3D(0.00503, 0.00618, 0.29754, 0.06936, 0.63127), new VcgWave3D(-0.01374, 0.01151, -0.08875, -0.04618, 0.39510), new VcgWave3D(0.00875, 0.00754, -0.12353, -0.14482, -0.53104), new VcgWave3D(0.00908, 0.01522, 0.08667, -0.05330, -0.83719) },
                new VcgWave3D[] { new VcgWave3D(0.04218, 0.04477, -0.03730, -0.04487, -0.02160), new VcgWave3D(0.16165, 0.05711, -0.05254, -0.04040, 0.08032), new VcgWave3D(0.23563, 0.03908, -0.00528, 0.01815, 0.20225) },
                0.1050, 8.00, 1.6500, 0.3000, 0.1800, 0.1700, 0.32523, -0.0800));
            // rvh <- PTB-XL RVH (Folds 1-8 fit r=0.9648)
            Register(new VcgProfile3D("rvh",
                new VcgWave3D[] { new VcgWave3D(-0.15160, 0.03195, 0.01842, 0.04468, -0.00452), new VcgWave3D(-0.09232, 0.04000, 0.00068, -0.04002, -0.03084) },
                new VcgWave3D[] { new VcgWave3D(-0.00793, 0.01128, 0.34492, 0.19447, 0.53512), new VcgWave3D(0.00819, 0.00870, -0.16131, -0.17698, -0.36537), new VcgWave3D(-0.01501, 0.01124, -0.16861, -0.08306, -0.05414), new VcgWave3D(0.00246, 0.00715, 0.42489, 0.18920, 0.81216), new VcgWave3D(0.04731, 0.01618, -0.07596, 0.05723, 0.16477) },
                new VcgWave3D[] { new VcgWave3D(0.04000, 0.02600, -0.20038, -0.06576, -0.37628), new VcgWave3D(0.18115, 0.06389, 0.02471, -0.04060, -0.00098), new VcgWave3D(0.25409, 0.04447, 0.12761, 0.03476, 0.16133) },
                0.0950, 115.00, 1.3000, 0.3200, 0.2200, 0.1600, 0.31112, 0.0000));
            // lae_p_mitrale <- PTB-XL LAO_LAE (Folds 1-8 fit r=0.9906)
            Register(new VcgProfile3D("lae_p_mitrale",
                new VcgWave3D[] { new VcgWave3D(-0.15287, 0.04000, 0.02412, 0.06950, -0.01486), new VcgWave3D(-0.10973, 0.04000, -0.00714, -0.07427, -0.02296) },
                new VcgWave3D[] { new VcgWave3D(0.00455, 0.01367, 0.50723, -0.17449, 0.03779), new VcgWave3D(0.01778, 0.00876, -0.14596, -0.04867, -0.60094), new VcgWave3D(-0.01345, 0.00973, 0.05066, 0.08835, 0.23631), new VcgWave3D(-0.00240, 0.00926, 0.16201, 0.21780, -0.58926), new VcgWave3D(0.03352, 0.01486, -0.01204, -0.03525, -0.14876) },
                new VcgWave3D[] { new VcgWave3D(0.06714, 0.03566, -0.03075, -0.04509, -0.00048), new VcgWave3D(0.17727, 0.05262, -0.04398, -0.02454, 0.09686), new VcgWave3D(0.23990, 0.04117, 0.02391, 0.04817, 0.19317) },
                0.0880, 25.00, 1.3800, 0.3500, 0.2300, 0.1800, 0.31929, 0.0000));
            // rae_p_pulmonale <- PTB-XL RAO_RAE (Folds 1-8 fit r=0.9744)
            Register(new VcgProfile3D("rae_p_pulmonale",
                new VcgWave3D[] { new VcgWave3D(-0.14479, 0.02563, -0.00062, 0.09688, -0.04825), new VcgWave3D(-0.07652, 0.02070, 0.00030, -0.07597, -0.02389) },
                new VcgWave3D[] { new VcgWave3D(-0.02875, 0.01268, 0.00226, -0.09026, 0.04798), new VcgWave3D(-0.00047, 0.00550, 0.03211, 0.28408, -0.20903), new VcgWave3D(-0.01270, 0.00918, 0.08475, 0.11071, 0.25729), new VcgWave3D(-0.00127, 0.00952, 0.28590, 0.22893, -0.20985), new VcgWave3D(0.01299, 0.01145, -0.09233, -0.09808, -0.70621) },
                new VcgWave3D[] { new VcgWave3D(0.05046, 0.03399, -0.01636, -0.09361, -0.00775), new VcgWave3D(0.15044, 0.04596, 0.00254, -0.06908, 0.09073), new VcgWave3D(0.21807, 0.03704, 0.04401, 0.06214, 0.16500) },
                0.0850, 75.00, 1.1500, 0.3500, 0.3200, 0.1600, 0.29691, 0.0000));
            // hocm <- PTB-XL SEHYP (Folds 1-8 fit r=0.9794)
            Register(new VcgProfile3D("hocm",
                new VcgWave3D[] { new VcgWave3D(-0.14448, 0.02581, 0.01018, 0.05218, 0.00025), new VcgWave3D(-0.10959, 0.02069, 0.01923, -0.02445, -0.02291) },
                new VcgWave3D[] { new VcgWave3D(-0.05791, 0.01536, -0.00533, -0.02639, -0.04326), new VcgWave3D(-0.00643, 0.01220, 1.36288, 0.84910, 0.82610), new VcgWave3D(-0.01470, 0.01211, -0.67020, -0.51987, 0.01774), new VcgWave3D(0.01013, 0.00884, -0.10711, -0.06662, -1.07335), new VcgWave3D(0.03157, 0.01223, -0.02591, -0.02113, -0.17597) },
                new VcgWave3D[] { new VcgWave3D(0.10833, 0.05296, -0.02724, -0.02512, 0.06989), new VcgWave3D(0.21488, 0.03803, -0.12000, -0.19626, 0.10907), new VcgWave3D(0.22177, 0.04354, 0.16196, 0.24780, 0.24936) },
                0.0950, 15.00, 1.6500, 0.3000, 0.1800, 0.1600, 0.32221, 0.0000));
            // stemi_inferior <- PTB-XL IMI_ACUTE (Folds 1-8 fit r=0.9864)
            Register(new VcgProfile3D("stemi_inferior",
                new VcgWave3D[] { new VcgWave3D(-0.16695, 0.02936, 0.01512, 0.01138, 0.00325), new VcgWave3D(-0.09140, 0.04000, 0.00709, -0.02997, -0.01422) },
                new VcgWave3D[] { new VcgWave3D(-0.02400, 0.01597, 0.03787, -0.05913, 0.08603), new VcgWave3D(-0.01381, 0.00855, 0.13603, -0.08189, 0.34490), new VcgWave3D(0.00086, 0.00990, 0.84432, 0.05800, 0.37569), new VcgWave3D(0.01005, 0.01069, -0.06608, -0.15071, -0.64266), new VcgWave3D(0.02345, 0.01886, 0.03231, -0.05866, -0.18499) },
                new VcgWave3D[] { new VcgWave3D(0.05247, 0.05593, -0.08030, 0.01162, -0.07198), new VcgWave3D(0.18074, 0.04283, -0.13472, 0.08409, -0.58992), new VcgWave3D(0.19000, 0.04716, 0.08190, -0.03948, 0.71428) },
                0.0900, 45.00, 1.2000, 0.4500, 0.1800, 0.1600, 0.31929, 0.3500));
            // stemi_anterior <- PTB-XL AMI_ACUTE (Folds 1-8 fit r=0.9912)
            Register(new VcgProfile3D("stemi_anterior",
                new VcgWave3D[] { new VcgWave3D(-0.15582, 0.02917, 0.01381, 0.02579, -0.00697), new VcgWave3D(-0.09046, 0.03679, 0.00996, -0.02706, -0.02190) },
                new VcgWave3D[] { new VcgWave3D(-0.08000, 0.01170, -0.00599, 0.00580, -0.00283), new VcgWave3D(0.01397, 0.00964, 0.03068, -0.09223, -0.70520), new VcgWave3D(-0.01453, 0.00652, 0.14869, 0.04160, 0.23051), new VcgWave3D(0.00025, 0.00861, 0.69858, 0.20387, 0.01954), new VcgWave3D(0.03136, 0.01581, -0.01193, -0.03236, -0.15685) },
                new VcgWave3D[] { new VcgWave3D(0.05876, 0.07063, -0.03739, -0.02682, -0.01043), new VcgWave3D(0.22557, 0.06858, -0.05606, 0.02088, 0.03770), new VcgWave3D(0.28009, 0.04736, 0.01067, 0.00262, -0.09455) },
                0.0900, 45.00, 1.1000, 0.5500, 0.1800, 0.1500, 0.30609, 0.4500));
            // old_anterior_mi <- PTB-XL AMI_CHRONIC (Folds 1-8 fit r=0.9912)
            Register(new VcgProfile3D("old_anterior_mi",
                new VcgWave3D[] { new VcgWave3D(-0.14599, 0.02434, 0.01237, 0.01033, -0.01503), new VcgWave3D(-0.09517, 0.02312, 0.00158, -0.02642, -0.01940) },
                new VcgWave3D[] { new VcgWave3D(-0.00750, 0.01009, 0.35423, 0.09589, -0.16602), new VcgWave3D(0.01269, 0.00606, -0.10207, -0.11185, -0.03163), new VcgWave3D(-0.05704, 0.01430, -0.00137, -0.01965, -0.01925), new VcgWave3D(0.00629, 0.00938, 0.39059, -0.02662, -0.06142), new VcgWave3D(0.01153, 0.01458, 0.03118, -0.22630, -0.42197) },
                new VcgWave3D[] { new VcgWave3D(0.05484, 0.04862, -0.03036, -0.02332, 0.01397), new VcgWave3D(0.18212, 0.05330, -0.02743, 0.00196, 0.10700), new VcgWave3D(0.23915, 0.03713, 0.01548, 0.04441, 0.09743) },
                0.0920, 40.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.32836, 0.0000));
            // ext_ant_stemi <- PTB-XL ALMI_ACUTE (Folds 1-8 fit r=0.9817)
            Register(new VcgProfile3D("ext_ant_stemi",
                new VcgWave3D[] { new VcgWave3D(-0.15482, 0.02055, 0.02191, 0.01682, -0.00954), new VcgWave3D(-0.08046, 0.02043, -0.00052, -0.02367, -0.03545) },
                new VcgWave3D[] { new VcgWave3D(-0.02184, 0.01229, -0.12559, -0.07840, -0.24189), new VcgWave3D(0.00016, 0.00946, 0.58360, 0.23794, -0.17777), new VcgWave3D(-0.01855, 0.01096, 0.17556, 0.09636, 0.39368), new VcgWave3D(0.01643, 0.01140, -0.05157, -0.19101, -0.67970), new VcgWave3D(0.04561, 0.01245, -0.04028, -0.04471, -0.07916) },
                new VcgWave3D[] { new VcgWave3D(0.10344, 0.03522, -0.03970, -0.02685, 0.01062), new VcgWave3D(0.21202, 0.04550, -0.05755, 0.02659, 0.06764), new VcgWave3D(0.28387, 0.04379, -0.04965, 0.01166, -0.10370) },
                0.0920, 20.00, 1.1500, 0.5200, 0.1800, 0.1600, 0.29911, 0.4800));
            // stemi_lateral <- PTB-XL LMI_ALL (Folds 1-8 fit r=0.9751)
            Register(new VcgProfile3D("stemi_lateral",
                new VcgWave3D[] { new VcgWave3D(-0.15257, 0.02034, 0.01413, 0.01957, -0.00684), new VcgWave3D(-0.10867, 0.02006, 0.00830, -0.00994, -0.01969) },
                new VcgWave3D[] { new VcgWave3D(-0.02953, 0.01204, -0.00811, -0.05898, -0.05128), new VcgWave3D(-0.00192, 0.01149, 0.23421, 0.41268, -0.68181), new VcgWave3D(-0.06949, 0.01213, -0.00172, -0.02099, -0.02154), new VcgWave3D(-0.02040, 0.01212, -0.03203, 0.13103, 0.06943), new VcgWave3D(0.01445, 0.01246, -0.02370, -0.19954, -0.43582) },
                new VcgWave3D[] { new VcgWave3D(0.07493, 0.03430, -0.01150, -0.05099, 0.02597), new VcgWave3D(0.17449, 0.04089, 0.01510, -0.14269, -0.02949), new VcgWave3D(0.19000, 0.05445, -0.02064, 0.13238, 0.14512) },
                0.0900, -20.00, 1.2000, 0.4500, 0.1800, 0.1600, 0.30137, 0.4000));
            // stemi_posterior <- PTB-XL PMI_ALL (Folds 1-8 fit r=0.9836)
            Register(new VcgProfile3D("stemi_posterior",
                new VcgWave3D[] { new VcgWave3D(-0.14739, 0.03578, 0.01770, 0.01460, -0.00918), new VcgWave3D(-0.09136, 0.03999, 0.00189, -0.02514, -0.01992) },
                new VcgWave3D[] { new VcgWave3D(-0.01636, 0.00980, -0.01981, -0.12148, 0.36426), new VcgWave3D(0.00729, 0.00694, 0.20848, -0.18936, 0.75980), new VcgWave3D(0.00052, 0.01071, 0.72423, 0.20059, 1.76482), new VcgWave3D(0.01193, 0.00749, -0.11200, -0.00328, -0.96975), new VcgWave3D(0.01204, 0.01933, -0.03427, 0.05285, -0.53114) },
                new VcgWave3D[] { new VcgWave3D(0.05814, 0.06570, -0.04061, -0.00850, -0.11800), new VcgWave3D(0.21768, 0.04404, -0.07265, 0.03387, -0.10212), new VcgWave3D(0.24055, 0.04057, 0.08959, -0.02302, 0.19526) },
                0.0900, 70.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.30856, 0.4200));
            // nstemi_subendo <- PTB-XL NSTEMI_STD (Folds 1-8 fit r=0.9954)
            Register(new VcgProfile3D("nstemi_subendo",
                new VcgWave3D[] { new VcgWave3D(-0.15454, 0.02256, 0.01753, 0.01223, -0.01478), new VcgWave3D(-0.08035, 0.02343, 0.00126, -0.02371, -0.02960) },
                new VcgWave3D[] { new VcgWave3D(-0.01068, 0.01085, 0.00629, 0.05207, 0.39869), new VcgWave3D(0.00300, 0.00550, 0.30686, 0.03351, 0.20780), new VcgWave3D(-0.00361, 0.01022, 0.71092, 0.26610, -0.06624), new VcgWave3D(0.01307, 0.00730, 0.12843, -0.14905, -0.43234), new VcgWave3D(0.02163, 0.01217, 0.03465, -0.09424, -0.30630) },
                new VcgWave3D[] { new VcgWave3D(0.05904, 0.03479, -0.04382, -0.03817, -0.02488), new VcgWave3D(0.16345, 0.05285, -0.06292, -0.03742, 0.04730), new VcgWave3D(0.23559, 0.03672, -0.01528, 0.01575, 0.13652) },
                0.0860, 50.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.30137, -0.2600));
            // long_qt <- PTB-XL LNGQT (Folds 1-8 fit r=0.9873)
            Register(new VcgProfile3D("long_qt",
                new VcgWave3D[] { new VcgWave3D(-0.13787, 0.02064, 0.01670, 0.02332, -0.04994), new VcgWave3D(-0.07671, 0.02054, -0.00746, -0.04834, -0.07037) },
                new VcgWave3D[] { new VcgWave3D(-0.01924, 0.01222, -0.15513, -0.08322, -0.22365), new VcgWave3D(0.00121, 0.00795, 0.69772, 0.25936, 0.59333), new VcgWave3D(-0.01265, 0.01077, 0.26763, 0.12154, 0.62729), new VcgWave3D(0.01519, 0.00949, -0.00496, -0.13104, -0.71346), new VcgWave3D(0.03709, 0.01215, -0.01976, -0.04478, -0.10796) },
                new VcgWave3D[] { new VcgWave3D(0.08450, 0.03332, -0.02982, -0.04393, -0.04369), new VcgWave3D(0.19222, 0.04335, -0.02173, -0.03752, 0.01961), new VcgWave3D(0.26033, 0.04740, 0.04444, 0.01108, 0.12389) },
                0.0850, 60.00, 1.2500, 0.4200, 0.1800, 0.1600, 0.48000, 0.0000));
            // low_voltage <- PTB-XL LVOLT (Folds 1-8 fit r=0.9799)
            Register(new VcgProfile3D("low_voltage",
                new VcgWave3D[] { new VcgWave3D(-0.14519, 0.03178, 0.01847, 0.03368, 0.00214), new VcgWave3D(-0.08330, 0.03972, -0.00091, -0.03767, -0.01821) },
                new VcgWave3D[] { new VcgWave3D(-0.01087, 0.01411, 0.01097, -0.01413, 0.15768), new VcgWave3D(0.00000, 0.00729, 0.35026, 0.15925, -0.23941), new VcgWave3D(-0.01303, 0.00586, 0.12678, 0.06403, 0.16118), new VcgWave3D(0.01449, 0.00853, 0.00194, -0.04839, -0.53175), new VcgWave3D(0.03263, 0.01278, -0.01211, -0.01626, -0.09748) },
                new VcgWave3D[] { new VcgWave3D(0.06933, 0.03679, -0.00971, -0.02243, 0.01127), new VcgWave3D(0.19437, 0.05460, -0.00134, -0.01732, 0.08182), new VcgWave3D(0.24959, 0.04371, 0.05821, 0.05208, 0.11033) },
                0.0850, 55.00, 0.8500, 0.2200, 0.1200, 0.1600, 0.31375, 0.0000));
            // digoxin_effect <- PTB-XL DIG (Folds 1-8 fit r=0.9916)
            Register(new VcgProfile3D("digoxin_effect",
                new VcgWave3D[] { new VcgWave3D(-0.21104, 0.03622, -0.00411, -0.00797, -0.02254), new VcgWave3D(-0.10591, 0.03848, -0.00217, -0.01373, -0.03483) },
                new VcgWave3D[] { new VcgWave3D(-0.01157, 0.00977, 0.05672, 0.03597, 0.38356), new VcgWave3D(0.00357, 0.00550, 0.27457, 0.15726, 0.45092), new VcgWave3D(-0.00436, 0.00857, 0.50305, 0.29985, 0.22926), new VcgWave3D(0.00998, 0.00894, 0.13301, -0.04104, -0.47943), new VcgWave3D(0.01588, 0.01680, 0.01792, -0.03343, -0.29277) },
                new VcgWave3D[] { new VcgWave3D(0.07418, 0.06103, -0.05447, -0.04588, -0.06334), new VcgWave3D(0.20175, 0.04828, -0.13160, -0.12381, -0.10713), new VcgWave3D(0.21577, 0.04961, 0.10840, 0.09670, 0.16714) },
                0.0850, 60.00, 1.2500, 0.1800, 0.1700, 0.1900, 0.28000, -0.1600));
            // pvc_bigeminy <- PTB-XL BIGU (Folds 1-8 fit r=0.9848)
            Register(new VcgProfile3D("pvc_bigeminy",
                new VcgWave3D[] { new VcgWave3D(-0.16562, 0.02267, 0.00304, 0.03466, 0.00991), new VcgWave3D(-0.13016, 0.01992, 0.01293, 0.00554, -0.00806) },
                new VcgWave3D[] { new VcgWave3D(-0.08466, 0.01352, 0.00513, -0.02033, -0.01258), new VcgWave3D(0.00160, 0.01202, 0.98548, 0.64746, 1.44334), new VcgWave3D(0.00742, 0.01210, -0.43511, -0.48421, -1.65818), new VcgWave3D(0.03719, 0.01295, 0.01845, 0.00261, -0.12954), new VcgWave3D(0.12566, 0.01376, -0.00776, -0.01423, 0.00693) },
                new VcgWave3D[] { new VcgWave3D(0.04000, 0.05170, -0.03608, -0.04406, 0.03715), new VcgWave3D(0.21397, 0.05293, -0.02450, -0.02995, 0.11870), new VcgWave3D(0.24989, 0.03984, 0.07398, 0.06400, 0.13437) },
                0.0850, 60.00, 1.2500, 0.3500, 0.1800, 0.1600, 0.32221, 0.0000));
            // vvi_pacemaker <- PTB-XL PACE (Folds 1-8 fit r=0.9640)
            Register(new VcgProfile3D("vvi_pacemaker",
                new VcgWave3D[] {  },
                new VcgWave3D[] { new VcgWave3D(-0.11500, 0.03600, -0.00391, -0.02422, -0.06403), new VcgWave3D(-0.00814, 0.02388, 0.22260, -0.63310, 0.13726), new VcgWave3D(0.00427, 0.01436, 0.28567, -0.44596, -0.43212), new VcgWave3D(0.03239, 0.01411, 0.10949, -0.37942, -0.15626), new VcgWave3D(0.09776, 0.01634, -0.01053, 0.04427, 0.01648) },
                new VcgWave3D[] { new VcgWave3D(0.07709, 0.04173, -0.02670, -0.03606, -0.08918), new VcgWave3D(0.18939, 0.05293, -0.08183, 0.14498, -0.03761), new VcgWave3D(0.25752, 0.04192, -0.04048, 0.21578, 0.07919) },
                0.1450, -35.00, 1.2500, 0.3500, 0.0000, 0.0000, 0.33162, 0.0000));
        }
    }
}
