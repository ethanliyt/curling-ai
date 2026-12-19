using UnityEngine;
using UnityEngine.UI;

namespace CurlingBridge
{
    /// <summary>
    /// Typed view of the game's state and controls (see docs/SPEC.md §7).
    /// All shot inputs go through the game's own UI objects so the game's own
    /// error model applies, exactly as for a human or the game's RandomThrow.
    /// </summary>
    internal sealed class GameAccess
    {
        public readonly GameController GC;

        public GameAccess(GameController gc) { GC = gc; }

        // ---- GameController -------------------------------------------------------
        public Game Game => GC.game;
        public Rock Rock => GC.rock;
        public GameObject Broom => Refl.Get<GameObject>(GC, "broom");
        public ButtonHandle Handle => Refl.Get<ButtonHandle>(GC, "handle");
        public Dropdown WeightDd => Refl.Get<Dropdown>(GC, "weight");
        public Dropdown WeightTolDd => Refl.Get<Dropdown>(GC, "dropdownWeightTolerance");
        public Dropdown LineTolDd => Refl.Get<Dropdown>(GC, "dropdownLineTolerance");
        public CanvasGroup DeliverGroup => Refl.Get<CanvasGroup>(GC, "cgButtonDeliverStone");
        public CanvasGroup NextEndGroup => Refl.Get<CanvasGroup>(GC, "cgButtonNextEnd");
        public ToggleSweep Sweep => Refl.Get<ToggleSweep>(GC, "toggleSweep");
        public GameObject LaserWeight => Refl.Get<GameObject>(GC, "goLaserWeight");
        public float[] Df => Refl.Get<float[]>(GC, "Df");
        public float[] ThinkingTime => Refl.Get<float[]>(GC, "thinkingTime");

        public bool Auto
        {
            get => Refl.Get<bool>(GC, "AUTO");
            set => Refl.Set(GC, "AUTO", value);
        }

        public bool Demo
        {
            get => Refl.Get<bool>(GC, "DEMO");
            set => Refl.Set(GC, "DEMO", value);
        }

        public bool StartPanelHidden => GameController.canvasGameStartIsHidden;
        public bool HasGame => GC.game != null;

        // ---- Game -------------------------------------------------------------------
        public int ShotIndex => Refl.Get<int>(Game, "currentRockOutOf15");
        public int EndIndex => Refl.Get<int>(Game, "currentEnd");
        public int[] Hammers => Refl.Get<int[]>(Game, "hammers");
        public int[,] Scores => Refl.Get<int[,]>(Game, "scores");
        public int[] Totals => Refl.Get<int[]>(Game, "totalScore");
        public Shot[,] Shots => Refl.Get<Shot[,]>(Game, "shots");
        public bool EndComplete => Game.CurrentEndIsComplete();
        public bool GameComplete => Game.IsComplete();
        public bool RocksMoving => Game != null && Game.RocksAreMoving();

        public int HammerTeam
        {
            get
            {
                int e = EndIndex;
                var h = Hammers;
                return (e >= 0 && e < h.Length) ? h[e] : -1;
            }
        }

        /// <summary>Team throwing shot <see cref="ShotIndex"/> (hammer team throws odd indices).</summary>
        public int TeamToThrow
        {
            get
            {
                int s = ShotIndex, h = HammerTeam;
                if (h < 0 || s < 0 || s > 15) return -1;
                return (s % 2 == 1) ? h : 1 - h;
            }
        }

        public int[,] Skills => Refl.Get<int[,]>(GC.teamsSkills, "teamsSkills");
        public int[] Ice => Refl.Get<int[]>(GC.iceSettings, "iceSettings");
        public float PhysicsK => Refl.Get<float>(GC.physics, "k");

        // ---- Controls ---------------------------------------------------------------

        /// <summary>
        /// Set broom, weight, tolerances and handle in that order (the weight resets the
        /// weight tolerance; moving the broom later resets the handle: see Bridge.HoldCall). Call
        /// <see cref="Deliver"/> in the same frame to throw exactly this call.
        /// </summary>
        public void ApplyCall(float broomX, float broomY, int weight, int lineTol, int weightTol, bool cw)
        {
            var broom = Broom;
            var p = broom.transform.position;
            p.x = Mathf.Clamp(broomX, -7f, 7f);
            p.y = Mathf.Clamp(broomY, -6f, 21f);     // the game's own limits for a broom placed on the ice
            p.z = -0.01f;
            broom.transform.position = p;
            WeightDd.value = Mathf.Clamp(weight, 0, 40);
            WeightTolDd.value = Mathf.Clamp(weightTol, 0, 2);
            LineTolDd.value = Mathf.Clamp(lineTol + 1, 0, 2);
            if (cw) Handle.CW(); else Handle.CCW();
        }

        public void Deliver()
        {
            DeliverGroup.interactable = true;
            GC.DeliverRock();
        }

        public void LockDelivery(bool locked)
        {
            var g = DeliverGroup;
            g.interactable = !locked;
            g.blocksRaycasts = !locked;
            g.alpha = locked ? 0.35f : 1f;
        }

        /// <summary>Start or stop a team's sweepers through the game's own toggle. The game ignores a stop
        /// while that team's Shift key is held (it means "keep sweeping"); with <paramref name="force"/>
        /// (the AI's stones) the stop is carried out anyway.</summary>
        public void SetSweeping(int team, bool on, bool force = false)
        {
            var s = Sweep;
            if (team == 0) { if (on) s.StartSweepingYellow(); else s.StopSweepingYellow(); }
            else { if (on) s.StartSweepingBlue(); else s.StopSweepingBlue(); }
            if (force && !on && s.isSweeping(team))
            {
                Refl.Set(s, team == 0 ? "sweepYellow" : "sweepBlue", false);
                var button = Refl.Get<Button>(s, team == 0 ? "buttonSweepYellow" : "buttonSweepBlue");
                if (button != null) button.colors = Refl.Get<ColorBlock>(s, "cbStandard");
            }
        }

        public bool IsSweeping(int team) => Sweep.isSweeping(team);

        /// <summary>The game's noisy sweeper-call stop estimate (green line), SPEC §5.</summary>
        public float SweeperEstimateY
        {
            get
            {
                var lw = LaserWeight;
                return lw != null ? lw.transform.position.y : float.NaN;
            }
        }

        public bool HitAnother(Rock r) => Refl.Get<bool>(r, "boolHitAnotherRockInPlay");

        public float BroomX => Broom.transform.position.x;
        public float BroomY => Broom.transform.position.y;
        public bool BroomActive => Broom.activeInHierarchy;
    }
}
