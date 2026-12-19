using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.UI;

namespace CurlingBridge
{
    /// <summary>Sweeping plan for one delivered stone (SPEC §5: uses only the noisy sweeper call).</summary>
    internal sealed class SweepPlan
    {
        public int Team;
        public Rock Rock;
        public string Mode = "none";   // none | weight | always
        public float TargetY;          // desired stopping y (weight mode)
        public float Margin = 0.25f;   // sweep while the call is short by more than this (ft)
        public bool StopOnContact = true;
        public bool Active;
        public bool Want;
        // Sweep model from the engine: friction constant k and this team's sweep multiplier m.
        // With them the controller dead-reckons its own effect between the sweepers' reads
        // (every 3 s) instead of sweeping in 3-second blocks and overshooting.
        public float K = -1f, M = -1f;
        public float LastRead = float.NaN, E = float.NaN, VEst, Gain;
    }

    internal sealed class R7Snapshot
    {
        public int Key, End, Shot, Thrower;
        public readonly Vector3[,] Pos = new Vector3[2, 8];
        public readonly List<int[]> Protected = new List<int[]>();
    }

    internal sealed class R7Violation
    {
        public R7Snapshot Snap;
        public int Victim, Offender;
        public List<int[]> Moved;
        public JObject Msg;            // the "r7_violation" message, sent again if the engine restarts before it answers
    }

    /// <summary>
    /// The in-game half of the curling AI. Exposes game state to the Python engine,
    /// throws the AI team's stones through the game's own controls, sweeps them,
    /// enforces the no-tick rule (R7, missing from the game) and draws the coach overlay.
    /// </summary>
    public sealed class Bridge : MonoBehaviour
    {
        public static Bridge Instance { get; private set; }
        public const int ProtocolVersion = 1;
        private const float CentreLineTouch = 0.46f + 0.25f / 12f;   // stone radius + half line width

        private GameAccess _g;
        private Net _net;

        // configuration
        private readonly HashSet<int> _aiTeams = new HashSet<int>();
        private readonly HashSet<int> _autoSweepTeams = new HashSet<int>();
        private float _displayDelay = 2.0f;
        private bool _matchMode = true;
        private bool _drillMode;          // drills: R retries, J loads the next one
        private float _drillReadyAt;      // send "drill_ready" once moved stones have left the hack
        private bool _autoNextEnd;
        private float _autoNextEndDelay = 3f;
        private bool _enforceNoTick = true;
        private bool _overlayVisible = true;
        // The coach overlay folds to one bar (M) with Hint and Grade on it: by itself at every new turn
        // ("fold between turns", saved), and it opens when you ask for something (G, L, X, a drill).
        private bool _collapsed;
        private bool _autoFold = true;
        // It also steps aside while stones move, so the path into the house isn't covered ("hide while
        // stones move", saved), and comes back once every stone has been still for StillSeconds.
        // M, O, G or L during the throw bring it back for that throw.
        private bool _hideWhileMoving = true;
        private bool _aside;              // hidden this frame because stones are moving
        private bool _asidePeek;          // you asked for it during this throw
        private float _asideUntil = -1f;
        private const float StillSeconds = 0.4f;
        private const string PrefScale = "CurlingAI.OverlayScale", PrefAutoFold = "CurlingAI.OverlayAutoFold",
                             PrefHideMoving = "CurlingAI.OverlayHideMoving";
        private float _resizeMouseX0, _resizeScale0, _resizeWidth0;

        // Your call for each stone as it was thrown (key: end * 100 + shot), so a retake starts from
        // the same call. The game's own Undo puts back broom, weight and handle but not the two
        // tolerances, and its broom script then changes the handle and sometimes the side (HoldCall).
        private readonly Dictionary<int, JObject> _thrownCalls = new Dictionary<int, JObject>();
        // Records kept while the engine is away (it was restarted mid-game), sent when it is back.
        private readonly Queue<string> _outbox = new Queue<string>();
        private const int OutboxMax = 400;
        // The weight called for the stone now moving (PinWeightWhileMoving).
        private bool _pinWeight;
        private int _pinnedWeight, _pinnedWeightTol;
        // Overlay buttons change what the overlay shows (a new panel, the no-tick prompt gone). IMGUI
        // lays a pass out before it runs it, so a change in the middle of a pass asks for controls
        // that were never laid out: button actions run once the pass is over.
        private readonly List<Action> _afterGui = new List<Action>();
        // Testing: "overlay_click" presses an overlay button from inside a GUI pass, as a mouse click
        // does; CURLING_BRIDGE_GUI_IMMEDIATE=1 runs button actions mid-pass as they were before
        // 2026-12-17, so the check can show the layout error they caused.
        private string _guiClick;
        private static readonly bool GuiImmediate = Environment.GetEnvironmentVariable("CURLING_BRIDGE_GUI_IMMEDIATE") == "1";

        // turn state
        private int _turnKey = int.MinValue;
        private int _turnSerial;
        private int _awaitingTurnId = -1;
        private JObject _pendingPlay;
        private float _playAt;
        private bool _deliveredThisTurn;

        private SweepPlan _sweep;
        private R7Snapshot _r7Snap;
        private R7Violation _r7Pending;

        // reporting
        private int _reportedEnd = -1;
        private int _reportedShots = -1;
        private int _reportedEndResult = -1;
        private bool _reportedGameOver;
        private float _nextEndAt = -1f;

        // overlay
        private string _banner = "";
        private string _coach = "";
        private string _status = "";
        private GUIStyle _box, _title, _bannerStyle, _text;
        private Button[] _matchLocked;
        private static readonly string[] MatchLockedNames =
            { "ButtonReSweep", "ButtonAllowRockRepositioningAbility", "ButtonRandomThrow", "ButtonAuto", "ButtonDemo" };

        // power: the game ran (and drew) at the screen's refresh rate, 120 Hz on a MacBook Pro, even when
        // nothing moved, and its per-frame work costs more than the drawing. Run at 60 frames a second while
        // stones move, the AI throws or you use the game; when idle for 2 s, run at 20 (drawing 10) with the
        // game in front and at 10 behind other windows. Physics and the sweep controller run at their own
        // fixed rate whatever the frame rate.
        private const int ActiveFps = 60;
        private const float IdleAfterSeconds = 2f;
        private const int IdleFps = 20, IdleFrameInterval = 2;     // in front: draw every 2nd frame, 10 fps
        private const int BackgroundFps = 10;                      // behind other windows: 10 fps
        private bool _powerInit;
        private float _lastActive;
        private Vector3 _lastMouse;
        private int _framesDrawn, _framesRun;
        private float _powerLogAt, _secsFocused, _secsInput, _secsBusy;

        internal void Init(GameController gc)
        {
            Instance = this;
            _g = new GameAccess(gc);
            _uiUser = Mathf.Clamp(PlayerPrefs.GetFloat(PrefScale, 1f), 0.6f, 1.8f);
            _autoFold = PlayerPrefs.GetInt(PrefAutoFold, 1) == 1;
            _hideWhileMoving = PlayerPrefs.GetInt(PrefHideMoving, 1) == 1;
            int port = 47321;
            var env = Environment.GetEnvironmentVariable("CURLING_BRIDGE_PORT");
            if (!string.IsNullOrEmpty(env) && int.TryParse(env, out var p)) port = p;
            _net = new Net(port);
            try
            {
                _net.Start();
                _status = "Waiting for the AI engine (127.0.0.1:" + port + ")";
            }
            catch (Exception e)
            {
                _status = "Network error: " + e.Message;
                Debug.LogError("[CurlingBridge] " + e);
            }
            Debug.Log("[CurlingBridge] ready. " + _status);
        }

        private void OnDestroy()
        {
            _net?.Dispose();
            if (Instance == this) Instance = null;
        }

        private void OnApplicationQuit() => _net?.Dispose();

        internal void OnRockInHack() { /* turn detection is polled in Update; hook kept for future use */ }

        // ------------------------------------------------------------------ frame loop

        private void OnApplicationFocus(bool focus)
        {
            if (focus) _lastActive = Time.unscaledTime;
        }

        /// <summary>Frame pacing for battery life (see ActiveFps). Off in batch mode, where nothing is drawn
        /// and the headless games must run as fast as they can.</summary>
        private void PowerPolicy()
        {
            if (Application.isBatchMode) return;
            float now = Time.unscaledTime;
            if (!_powerInit)
            {
                _powerInit = true;
                QualitySettings.vSyncCount = 0;          // let targetFrameRate set the pace
                Application.targetFrameRate = ActiveFps;
                _lastActive = now;
                _lastMouse = Input.mousePosition;
                _powerLogAt = now + 60f;
                Debug.Log($"[CurlingBridge] power: {ActiveFps} fps while anything moves or you use the game, "
                          + $"{IdleFps / IdleFrameInterval} fps drawn when idle (screen "
                          + $"{Screen.currentResolution.refreshRate} Hz)");
            }
            // only your input to the game counts: the mouse moving over other apps reaches the game too
            Vector3 mouse = Input.mousePosition;
            bool inWindow = mouse.x >= 0f && mouse.y >= 0f && mouse.x <= Screen.width && mouse.y <= Screen.height;
            bool input = Application.isFocused && (Input.anyKey || Input.mouseScrollDelta.sqrMagnitude > 0f
                                                   || (inWindow && (mouse - _lastMouse).sqrMagnitude > 4f));
            _lastMouse = mouse;
            // (the sheet turning round at the start of an end is stepped once a frame: at the idle frame
            // rate it took 4.5 s, and 9 s behind other windows, instead of 1.5 s)
            bool busy = _pendingPlay != null || (_sweep != null && _sweep.Active) || (_g.HasGame && _g.RocksMoving)
                        || SheetTurning();
            if (input || busy) _lastActive = now;
            float dt = Time.unscaledDeltaTime;
            if (Application.isFocused) _secsFocused += dt;
            if (input) _secsInput += dt;
            if (busy) _secsBusy += dt;
            bool idle = now - _lastActive > IdleAfterSeconds;
            int fps = !idle ? ActiveFps : Application.isFocused ? IdleFps : BackgroundFps;
            int interval = idle && Application.isFocused ? IdleFrameInterval : 1;
            if (Application.targetFrameRate != fps) Application.targetFrameRate = fps;
            if (UnityEngine.Rendering.OnDemandRendering.renderFrameInterval != interval)
                UnityEngine.Rendering.OnDemandRendering.renderFrameInterval = interval;
            _framesRun++;
            if (UnityEngine.Rendering.OnDemandRendering.willCurrentFrameRender) _framesDrawn++;
            if (now >= _powerLogAt)
            {
                Debug.Log($"[CurlingBridge] power: drew {_framesDrawn / 60f:0.0} frames a second over the last minute "
                          + $"(game loop {_framesRun / 60f:0} a second; in front {_secsFocused:0} s, your input "
                          + $"{_secsInput:0} s, stones moving or the AI throwing {_secsBusy:0} s)");
                _framesDrawn = _framesRun = 0;
                _secsFocused = _secsInput = _secsBusy = 0f;
                _powerLogAt = now + 60f;
            }
        }

        /// <summary>The overlay steps aside while any stone moves, and for StillSeconds after they all stop
        /// (so a stone that stops and is hit again doesn't flash it), unless you asked for it this throw.</summary>
        private void TrackMotion()
        {
            float now = Time.unscaledTime;
            if (_g.RocksMoving) _asideUntil = now + StillSeconds;
            bool moving = now < _asideUntil;
            if (!moving) _asidePeek = false;
            _aside = moving && _hideWhileMoving && !_asidePeek;
            if (_aside) _overlayRect = Rect.zero;      // nothing drawn, so nothing to shield from clicks
        }

        private void Update()
        {
            PowerPolicy();
            RunAfterGui();      // normally empty: OnGUI runs its own; this catches a pass that threw
            DrainInbox();
            if (!_g.HasGame) return;
            if (_drillReadyAt > 0f && Time.unscaledTime >= _drillReadyAt)
            {
                _drillReadyAt = 0f;
                SendState("drill_ready");
            }
            TrackMotion();      // before GuardSheetClicks: a hidden overlay mustn't block the sheet
            GuardSheetClicks();
            HandleHotkeys();
            ReportProgress();   // must run even when rock == null (set by NextEnd at game over)
            if (_g.Rock == null) return;
            DetectTurn();
            HideIntentMarkerIfStale();
            DetectDelivery();
            RunPendingPlay();
            RunAutoNextEnd();
        }

        private void LateUpdate()
        {
            if (_g == null || !_g.HasGame) return;
            if (_aiTeams.Count > 0)
            {
                if (_g.Auto) _g.Auto = false;
                if (_g.Demo) _g.Demo = false;
            }
            if (_sweep != null && _sweep.Active) _g.SetSweeping(_sweep.Team, _sweep.Want, _aiTeams.Contains(_sweep.Team));
            if (DeliveryLocked()) _g.LockDelivery(true);
            HoldBroom();
            PinWeightWhileMoving();
            if (_matchMode) EnforceMatchMode();
        }

        private void FixedUpdate()
        {
            if (_g != null && _g.HasGame) StepSweep();
        }

        // ------------------------------------------------------------------ turns

        private int CurrentKey => _g.EndIndex * 100 + _g.ShotIndex;

        private bool RockReadyInHack()
        {
            var r = _g.Rock;
            if (r == null || !_g.HasGame) return false;   // menu screen: no game yet
            int s = _g.ShotIndex;
            return r != null && r.IsInHack() && _g.StartPanelHidden && _g.BroomActive
                   && !_g.RocksMoving && !_g.EndComplete && !_g.GameComplete && s >= 0 && s <= 15;
        }

        /// <summary>The sheet turns round at the start of a game and of every end, with the broom hidden
        /// meanwhile. The game shows THROW at once, on the spot where Next End was, so a double-click (or
        /// Return) threw the first stone, the AI's included, with the default call.</summary>
        private bool SheetTurning()
        {
            return _g != null && _g.HasGame && _g.Rock != null && _g.StartPanelHidden && !_g.BroomActive
                   && !_g.EndComplete && !_g.GameComplete;
        }

        private bool DeliveryLocked()
        {
            if (_r7Pending != null) return true;
            if (_awaitingTurnId >= 0 || _pendingPlay != null) return true;
            if (SheetTurning()) return true;      // unlocked by BeginTurnIfAi once the broom is back
            return RockReadyInHack() && !_deliveredThisTurn && _aiTeams.Contains(_g.TeamToThrow);
        }

        private void DetectTurn()
        {
            if (!RockReadyInHack()) return;
            int key = CurrentKey;
            // The same stone is ready in the hack again after it was thrown: the game's Undo took back
            // an end's last stone. (After the last stone the shot index is 16, so one Undo lands on the
            // key this turn already had, and until 2026-12-17 that retake went unseen: no feedback, no
            // auto-sweep, the first throw's end result kept, and an AI last stone never thrown again.)
            bool sameAgain = key == _turnKey && _deliveredThisTurn;
            if (key == _turnKey && !sameAgain) return;
            int prevKey = _turnKey;
            bool prevDelivered = _deliveredThisTurn;
            // The game's Undo took a stone back (allowed in match games: a retake). The engine drops
            // the AI's think for the old turn, and the retaken stone's result is reported again.
            bool retake = prevKey != int.MinValue && (key < prevKey || sameAgain);
            _turnKey = key;
            _deliveredThisTurn = false;
            _pendingPlay = null;
            _awaitingTurnId = -1;
            _restoreFrames = 0;
            if (_autoFold && !_drillMode) _collapsed = true;
            StopSweepPlan();
            if (retake)
            {
                _r7Pending = null;                              // a no-tick prompt for the stone taken back is void
                _intentKey = _cloudKey = int.MinValue;          // and so are its target mark and outcome cloud
                RewindReports();
                RestoreThrownCall(key);                         // before the state below: it reports the controls
            }
            else if (prevDelivered) CheckNoTick(prevKey);
            TakeNoTickSnapshot(key);
            Send(new JObject { ["type"] = "state", ["reason"] = "rock_in_hack", ["retake"] = retake, ["state"] = StateJson() }, keep: true);
            if (_r7Pending == null) BeginTurnIfAi();
        }

        /// <summary>A retake starts from the call as it was thrown: the broom (where you put it, up the
        /// sheet included), weight, both tolerances and handle. For a stone the bridge did not see thrown
        /// the game's own record of the broom and handle is used.</summary>
        private void RestoreThrownCall(int key)
        {
            if (_aiTeams.Contains(_g.TeamToThrow)) return;      // the AI makes its call again
            if (_thrownCalls.TryGetValue(key, out var call)) ApplyCallJson(call);
            else
            {
                var shot = _g.Shots[_g.EndIndex, _g.ShotIndex];
                var rot = shot != null ? shot.GetThrownRotation() : Vector3.zero;
                if (rot.z == 0f) return;                        // a placed stone, never thrown: the game's defaults stand
                _g.Broom.transform.position = shot.GetAttemptedBroom();
                if (rot.z < 0f) _g.Handle.CW(); else _g.Handle.CCW();
            }
            HoldCall();
        }

        private const int HoldFrames = 6;

        /// <summary>Keep the broom and handle that were just written into the game's controls. One frame
        /// after any broom move made by code (ours, or the game's own Undo) the game's AdjustBroomPosition
        /// re-derives the broom from its feet and inch dropdowns and sets the handle to that side's
        /// default (left counter-clockwise, right clockwise); its two copies in the scene also disagree
        /// about the side of a broom near the centre line and can mirror it. In your games that flipped
        /// the handle on 7 retakes and mirrored the broom on 3. Putting both back for a few LateUpdates
        /// settles it: a model of the game script (every 0.1 in broom, both handles, ten histories) is
        /// stable after two.</summary>
        private void HoldCall()
        {
            _restoreBroom = _g.Broom.transform.position;
            _restoreCw = _g.Handle.isCW();
            _restoreFrames = HoldFrames;
        }

        /// <summary>The game computes the sweepers' read from the weight control as it stands, not from
        /// the weight that was thrown, so a weight key pressed while a stone moves changed how that stone
        /// was swept (the AI's included). The control stays where it was at release until the stones
        /// stop; the game resets it for the next stone anyway.</summary>
        private void PinWeightWhileMoving()
        {
            if (!_pinWeight) return;
            if (!_deliveredThisTurn || !_g.RocksMoving) { _pinWeight = false; return; }
            if (_g.WeightDd.value != _pinnedWeight) _g.WeightDd.value = _pinnedWeight;
            if (_g.WeightTolDd.value != _pinnedWeightTol) _g.WeightTolDd.value = _pinnedWeightTol;
        }

        private void BeginTurnIfAi()
        {
            int team = _g.TeamToThrow;
            if (!_aiTeams.Contains(team))
            {
                _g.LockDelivery(false);
                _status = "Your shot (" + TeamName(team) + ")";
                _banner = "";
                return;
            }
            _awaitingTurnId = ++_turnSerial;
            _g.LockDelivery(true);
            _status = _net.Connected ? "AI is thinking…" : "AI's turn: start the engine to continue";
            SendTurn();
        }

        private void SendTurn()
        {
            Send(new JObject { ["type"] = "turn", ["turn_id"] = _awaitingTurnId, ["state"] = StateJson() });
        }

        private void DetectDelivery()
        {
            if (_deliveredThisTurn) return;
            var r = _g.Rock;
            if (r == null || r.IsInHack() || !r.IsMoving() || CurrentKey != _turnKey) return;
            _deliveredThisTurn = true;
            _restoreFrames = 0;
            int team = _g.TeamToThrow;
            bool byAi = _aiTeams.Contains(team);
            var call = ControlsJson();
            if (!byAi)
            {
                _coachPanel = null; _coach = "";              // the throw's feedback replaces the old advice
                _thrownCalls[_turnKey] = call;                // a retake of this stone starts from it
            }
            _pinWeight = true;
            _pinnedWeight = _g.WeightDd.value;
            _pinnedWeightTol = _g.WeightTolDd.value;
            Send(new JObject
            {
                ["type"] = "delivered", ["end"] = _g.EndIndex, ["shot"] = _g.ShotIndex, ["team"] = team,
                ["by"] = byAi ? "ai" : "human", ["call"] = call,
            }, keep: true);
            if (!byAi && _autoSweepTeams.Contains(team)) StartHumanAutoSweep(team);
        }

        private void OnPlay(JObject m)
        {
            int id = m["turn_id"] != null ? (int)m["turn_id"] : -1;
            if (id != _awaitingTurnId || !_g.HasGame) { SendError("stale or unexpected turn_id " + id); return; }
            // Commands are read before DetectTurn each frame: if a stone was taken back since this turn
            // was asked for, the rock in the hack is not the one this call was made for. (Twice in your
            // games the AI's call landed in your controls this way and the retake was thrown with it.)
            if (CurrentKey != _turnKey || !_aiTeams.Contains(_g.TeamToThrow)) { SendError("stale play: the turn changed"); return; }
            if (RockReadyInHack())
            {
                ApplyCallJson(m);   // visible in the game's own controls during the delay
                HoldCall();         // and shown as called: the handle and side stay put
            }
            _banner = (string)m["banner"] ?? "";
            float delay = m["delay"] != null ? (float)m["delay"] : _displayDelay;
            _pendingPlay = m;
            _playAt = Time.unscaledTime + Mathf.Max(0f, delay);
            _awaitingTurnId = -1;
            _status = "AI is throwing";
        }

        private void RunPendingPlay()
        {
            if (_pendingPlay == null || Time.unscaledTime < _playAt) return;
            if (CurrentKey != _turnKey) { _pendingPlay = null; return; }     // the turn changed under it
            if (!RockReadyInHack())
            {
                // Not ready this frame: keep the call and throw when it is (dropping it left the AI's
                // turn waiting for ever). After 20 s, start the turn again instead.
                if (Time.unscaledTime > _playAt + 20f) { _pendingPlay = null; _turnKey = int.MinValue; }
                return;
            }
            var m = _pendingPlay;
            _pendingPlay = null;
            ApplyCallJson(m);   // re-apply in the delivery frame: moving the broom resets the handle
            _restoreFrames = 0;
            int team = _g.TeamToThrow;
            var rock = _g.Rock;
            _g.Deliver();
            var sw = m["sweep"] as JObject;
            if (sw != null)
            {
                _sweep = new SweepPlan
                {
                    Team = team,
                    Rock = rock,
                    Mode = (string)sw["mode"] ?? "none",
                    TargetY = sw["target_y"] != null ? (float)sw["target_y"] : 0f,
                    Margin = sw["margin"] != null ? (float)sw["margin"] : 0.25f,
                    StopOnContact = sw["stop_on_contact"] == null || (bool)sw["stop_on_contact"],
                    K = sw["k"] != null ? (float)sw["k"] : _sweepK,
                    M = sw["m"] != null ? (float)sw["m"] : SweepM(team),
                };
            }
        }

        private void ApplyCallJson(JObject m)
        {
            float broomX = (float)m["broom_x"];
            // the engine's calls sit on the tee line; a call of yours (a retake) may be up the sheet,
            // where you clicked the ice, and the game throws along the line through that point
            float broomY = m["broom_y"] != null ? (float)m["broom_y"] : 0f;
            int weight = (int)m["weight"];
            int lineTol = m["line_tol"] != null ? (int)m["line_tol"] : 0;
            int weightTol = m["weight_tol"] != null ? (int)m["weight_tol"] : (weight <= 3 ? 2 : weight <= 6 ? 1 : weight <= 20 ? 0 : 1);
            bool cw = string.Equals((string)m["handle"], "CW", StringComparison.OrdinalIgnoreCase);
            _g.ApplyCall(broomX, broomY, weight, lineTol, weightTol, cw);
        }

        // ------------------------------------------------------------------ sweeping

        private void StepSweep()
        {
            var s = _sweep;
            if (s == null) return;
            var r = s.Rock;
            if (r == null) { _sweep = null; return; }
            if (!r.IsMoving())
            {
                if (s.Active)
                {
                    s.Want = false;
                    _g.SetSweeping(s.Team, false, _aiTeams.Contains(s.Team));
                    s.Active = false;
                }
                return;
            }
            s.Active = true;
            bool want = false;
            if (r.Y() <= 93f && !(s.StopOnContact && _g.HitAnother(r)))
            {
                if (s.Mode == "weight")
                {
                    float read = _g.SweeperEstimateY;
                    bool model = s.K > 0f && s.M > 0f && s.M < 1f;
                    if (!model)
                    {
                        want = !float.IsNaN(read) && read > s.TargetY + s.Margin;
                    }
                    else
                    {
                        float y = r.Y();
                        if (!float.IsNaN(read) && read != s.LastRead)
                        {
                            // a fresh read: a blend of the original call (unaware of our sweeping)
                            // and the truth, so add back the share f of our gain it misses
                            s.LastRead = read;
                            s.E = read;
                            if (s.Gain > 0f && read < y) s.E -= (y - read) / (93f - read) * s.Gain;
                            float d = y - s.E;
                            s.VEst = d > 0f ? Mathf.Pow(d * s.K / 0.4f, 0.4f) : 0f;
                        }
                        want = !float.IsNaN(s.E) && s.E > s.TargetY + s.Margin;
                        if (s.VEst > 0f)
                        {
                            float dt = Time.fixedDeltaTime;
                            if (want)
                            {
                                float g = (1f - s.M) * s.VEst * dt;
                                s.E -= g;
                                s.Gain += g;
                            }
                            s.VEst = Mathf.Max(0f, s.VEst - (want ? s.M : 1f) * s.K / Mathf.Sqrt(s.VEst) * dt);
                        }
                    }
                }
                else if (s.Mode == "always")
                {
                    want = true;
                }
            }
            s.Want = want;
            _g.SetSweeping(s.Team, want, _aiTeams.Contains(s.Team));
        }

        private void StopSweepPlan()
        {
            if (_sweep != null) _g.SetSweeping(_sweep.Team, false, _aiTeams.Contains(_sweep.Team));
            _sweep = null;
        }

        private void StartHumanAutoSweep(int team)
        {
            int w = _g.WeightDd.value;
            if (w > 20) return;   // takeouts: no weight sweeping
            _sweep = new SweepPlan { Team = team, Rock = _g.Rock, Mode = "weight", TargetY = 93f - _g.Df[w],
                                     K = _sweepK, M = SweepM(team) };
        }

        // ------------------------------------------------------------------ no-tick (R7)

        private void TakeNoTickSnapshot(int key)
        {
            _r7Snap = null;
            int shot = _g.ShotIndex;
            if (!_enforceNoTick || shot >= 5) return;   // window: before the 6th stone
            var snap = new R7Snapshot { Key = key, End = _g.EndIndex, Shot = shot, Thrower = _g.TeamToThrow };
            var rocks = _g.Game.rocks;
            for (int t = 0; t < 2; t++)
                for (int n = 0; n < 8; n++)
                    snap.Pos[t, n] = rocks[t, n].GetPosition();
            int opp = 1 - snap.Thrower;
            for (int n = 0; n <= 1; n++)
            {
                var r = rocks[opp, n];
                if (r.IsGuard() && Mathf.Abs(r.X()) <= CentreLineTouch) snap.Protected.Add(new[] { opp, n });
            }
            _r7Snap = snap;
        }

        private void CheckNoTick(int prevKey)
        {
            var snap = _r7Snap;
            if (snap == null || snap.Key != prevKey || snap.Protected.Count == 0) return;
            var rocks = _g.Game.rocks;
            var moved = new List<int[]>();
            foreach (var tn in snap.Protected)
            {
                var r = rocks[tn[0], tn[1]];
                if (r.IsInPlay() && Mathf.Abs(r.X()) > CentreLineTouch) moved.Add(tn);
            }
            if (moved.Count == 0) return;
            var v = new R7Violation { Snap = snap, Victim = 1 - snap.Thrower, Offender = snap.Thrower, Moved = moved };
            _r7Pending = v;
            var movedJson = new JArray();
            foreach (var tn in moved) movedJson.Add(new JArray(tn[0], tn[1]));
            var before = new JArray();
            for (int t = 0; t < 2; t++)
                for (int n = 0; n < 8; n++)
                    before.Add(new JArray(t, n, snap.Pos[t, n].x, snap.Pos[t, n].y));
            v.Msg = new JObject
            {
                ["type"] = "r7_violation", ["end"] = snap.End, ["shot"] = snap.Shot,
                ["offender"] = v.Offender, ["victim"] = v.Victim, ["moved"] = movedJson,
                ["before"] = before, ["victim_is_ai"] = _aiTeams.Contains(v.Victim), ["state"] = StateJson(),
            };
            Send(v.Msg);        // sent again on reconnect while it is unanswered (HandleCommand "__connected")
            _status = _aiTeams.Contains(v.Victim)
                ? "No-tick violation: the AI is choosing the penalty"
                : "No-tick violation by " + TeamName(v.Offender) + ": choose the penalty";
        }

        private void ApplyR7Choice(bool restore)
        {
            var v = _r7Pending;
            if (v == null) return;
            _r7Pending = null;
            if (restore)
            {
                var rocks = _g.Game.rocks;
                var hack = _g.Rock;
                var delivered = rocks[v.Snap.Thrower, v.Snap.Shot / 2];
                for (int t = 0; t < 2; t++)
                    for (int n = 0; n < 8; n++)
                    {
                        var r = rocks[t, n];
                        if (r == hack || r == delivered) continue;
                        r.DisableCollider();
                        r.MoveToPosition(v.Snap.Pos[t, n], "R7");
                    }
                delivered.PlaceInStorage();
                for (int t = 0; t < 2; t++)
                    for (int n = 0; n < 8; n++)
                    {
                        var r = rocks[t, n];
                        if (r != hack && r.IsInPlay()) r.EnableCollider();
                    }
                if (_g.ShotIndex > 0) _g.Game.ResaveRockPositionsAfterRepositioning();
                _g.Game.SetFreeGuards();
                // the snapshot for the stone now in the hack was taken before the stones went back
                TakeNoTickSnapshot(_turnKey);
            }
            // the position the next stone is thrown in (the state sent at rock-in-hack was from before the choice)
            SendState(restore ? "r7_restored" : "r7_left", keep: true);
            BeginTurnIfAi();
        }

        // ------------------------------------------------------------------ reporting

        /// <summary>After the game's own Undo: shots from the current one on are reported again when
        /// they are thrown again (their first results are stale), and so is the end's result.</summary>
        private void RewindReports()
        {
            ClearEndScore();
            if (_g.EndIndex != _reportedEnd) return;
            _reportedShots = Math.Min(_reportedShots, _g.ShotIndex - 1);
            if (!_g.EndComplete && _reportedEndResult == _reportedEnd) _reportedEndResult = -1;
        }

        /// <summary>An end's last stone was taken back: its score is void until the end is scored again.
        /// The game scores an end by writing the winner's count and leaves the cells alone on a blank
        /// end, so a re-throw that blanked the end would have kept the first throw's score.</summary>
        private void ClearEndScore()
        {
            try
            {
                int end = _g.EndIndex;
                if (end < 0 || end > 8 || _g.EndComplete) return;
                var sc = _g.Scores;
                if (sc[0, end] == 0 && sc[1, end] == 0) return;
                sc[0, end] = 0;
                sc[1, end] = 0;
                var tot = _g.Totals;
                tot[0] = tot[1] = 0;
                for (int e = 0; e <= 8; e++) { tot[0] += sc[0, e]; tot[1] += sc[1, e]; }
                // scoreboard: the totals now; the end's own cells look like an end not yet played
                var totalText = Refl.Get<Text[]>(_g.GC, "textScore");
                var cells = Refl.Get<Text[,]>(_g.GC, "textScores");
                for (int t = 0; t < 2; t++)
                {
                    totalText[t].text = tot[t].ToString();
                    cells[t, end].text = end < 8 ? cells[t, end + 1].text : "";
                    cells[t, end].fontStyle &= ~FontStyle.Bold;
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning("[CurlingBridge] could not clear the end's score after a retake: " + e.Message);
            }
        }

        private void ReportProgress()
        {
            int end = _g.EndIndex;
            if (end < 0)
            {
                if (_g.GameComplete && !_reportedGameOver)
                {
                    // The final end is scored and the game finished inside one physics step
                    // (FinishEnd -> NextEnd -> FinishGame), so flush that end's results first.
                    if (_reportedEnd >= 0) FlushEnd(_reportedEnd);
                    _reportedGameOver = true;
                    var tot = _g.Totals;
                    Send(new JObject
                    {
                        ["type"] = "game_over", ["totals"] = new JArray(tot[0], tot[1]),
                        ["result"] = new JArray(_g.Game.Result(0), _g.Game.Result(1)),
                    }, keep: true);
                    _status = "Game over";
                }
                return;
            }
            if (end != _reportedEnd)
            {
                _reportedEnd = end;
                _reportedShots = -1;
            }
            var shots = _g.Shots;
            int limit = _g.EndComplete ? 15 : _g.ShotIndex - 1;
            for (int s = _reportedShots + 1; s <= limit; s++)
            {
                var shot = shots[end, s];
                if (shot == null) break;
                _reportedShots = s;
                Send(ShotResultJson(end, s, shot), keep: true);
            }
            if (_g.EndComplete && _reportedEndResult != end)
            {
                _reportedEndResult = end;
                var sc = _g.Scores;
                var tot = _g.Totals;
                Send(new JObject
                {
                    ["type"] = "end_result", ["end"] = end, ["scores"] = new JArray(sc[0, end], sc[1, end]),
                    ["totals"] = new JArray(tot[0], tot[1]), ["hammer"] = _g.HammerTeam, ["state"] = StateJson(),
                }, keep: true);
                if (_autoNextEnd) _nextEndAt = Time.unscaledTime + _autoNextEndDelay;
            }
        }

        private void FlushEnd(int end)
        {
            var shots = _g.Shots;
            for (int s = _reportedShots + 1; s <= 15; s++)
            {
                var shot = shots[end, s];
                if (shot == null) break;
                _reportedShots = s;
                Send(ShotResultJson(end, s, shot), keep: true);
            }
            if (_reportedEndResult == end) return;
            _reportedEndResult = end;
            var sc = _g.Scores;
            var tot = _g.Totals;
            Send(new JObject
            {
                ["type"] = "end_result", ["end"] = end, ["scores"] = new JArray(sc[0, end], sc[1, end]),
                ["totals"] = new JArray(tot[0], tot[1]), ["hammer"] = _g.Hammers[end],
            }, keep: true);
        }

        private void RunAutoNextEnd()
        {
            if (_nextEndAt < 0f || Time.unscaledTime < _nextEndAt) return;
            _nextEndAt = -1f;
            if (_g.EndComplete && _g.NextEndGroup.interactable) Refl.Call(_g.GC, "NextEnd");
        }

        private JObject ShotResultJson(int end, int s, Shot shot)
        {
            var ab = shot.GetAttemptedBroom();
            var tb = shot.GetThrownBroom();
            var tr = shot.GetThrownRotation();
            var fin = new JArray();
            for (int t = 0; t < 2; t++)
                for (int n = 0; n < 8; n++)
                {
                    var p = shot.FinalRockPosition(t, n);
                    fin.Add(new JArray(t, n, p.x, p.y, shot.RockShotIsComplete(t, n)));
                }
            int h = (end >= 0 && end < 9) ? _g.Hammers[end] : -1;
            return new JObject
            {
                ["type"] = "shot_result", ["end"] = end, ["shot"] = s, ["hammer"] = h,
                ["team"] = h < 0 ? -1 : (s % 2 == 1 ? h : 1 - h),
                ["attempted"] = new JObject { ["broom_x"] = ab.x, ["broom_y"] = ab.y, ["distance"] = shot.GetAttemptedDistance() },
                ["thrown"] = new JObject { ["broom_x"] = tb.x, ["distance"] = shot.GetThrownDistance(), ["cw"] = tr.z < 0f, ["spin"] = tr.z != 0f },
                ["final"] = fin,
            };
        }

        private JObject StateJson()
        {
            var o = new JObject();
            if (!_g.HasGame) { o["started"] = false; return o; }
            int end = _g.EndIndex;
            o["started"] = true;
            o["end"] = end;
            o["shot"] = _g.ShotIndex;
            o["hammer"] = _g.HammerTeam;
            o["team_to_throw"] = _g.TeamToThrow;
            o["end_complete"] = _g.EndComplete;
            o["game_over"] = _g.GameComplete;
            o["rocks_moving"] = _g.RocksMoving;
            o["overlay_aside"] = _aside;      // the coach overlay is hidden for moving stones
            var sc = _g.Scores;
            var s0 = new JArray();
            var s1 = new JArray();
            for (int e = 0; e < 9; e++) { s0.Add(sc[0, e]); s1.Add(sc[1, e]); }
            o["scores"] = new JArray(s0, s1);
            var tot = _g.Totals;
            o["totals"] = new JArray(tot[0], tot[1]);
            var hm = new JArray();
            foreach (var h in _g.Hammers) hm.Add(h);
            o["hammers"] = hm;
            var stones = new JArray();
            var rocks = _g.Game.rocks;
            for (int t = 0; t < 2; t++)
                for (int n = 0; n < 8; n++)
                {
                    var r = rocks[t, n];
                    if (r == null) continue;
                    stones.Add(new JObject
                    {
                        ["team"] = t, ["n"] = n, ["x"] = r.X(), ["y"] = r.Y(), ["in_play"] = r.IsInPlay(),
                        ["in_hack"] = r.IsInHack(), ["moving"] = r.IsMoving(), ["free_guard"] = r.IsFreeGuard(),
                    });
                }
            o["stones"] = stones;
            var sk = _g.Skills;
            o["skills"] = new JArray(new JArray(sk[0, 0], sk[0, 1], sk[0, 2], sk[0, 3]),
                                     new JArray(sk[1, 0], sk[1, 1], sk[1, 2], sk[1, 3]));
            var ice = _g.Ice;
            o["ice"] = new JArray(ice[0], ice[1], ice[2], ice[3]);
            o["k"] = _g.PhysicsK;
            var ai = new JArray();
            foreach (var t in _aiTeams) ai.Add(t);
            o["ai_teams"] = ai;
            o["controls"] = ControlsJson();
            var tt = _g.ThinkingTime;
            o["thinking_time"] = new JArray(tt[0], tt[1]);
            o["r7_pending"] = _r7Pending != null;
            return o;
        }

        private JObject ControlsJson()
        {
            return new JObject
            {
                ["broom_x"] = _g.BroomX, ["broom_y"] = _g.BroomY, ["weight"] = _g.WeightDd.value,
                ["weight_tol"] = _g.WeightTolDd.value, ["line_tol"] = _g.LineTolDd.value - 1,
                ["handle"] = _g.Handle.isCW() ? "CW" : "CCW",
            };
        }

        private JObject ConfigJson()
        {
            var ai = new JArray();
            foreach (var t in _aiTeams) ai.Add(t);
            var asw = new JArray();
            foreach (var t in _autoSweepTeams) asw.Add(t);
            return new JObject
            {
                ["ai_teams"] = ai, ["auto_sweep_teams"] = asw, ["display_delay"] = _displayDelay,
                ["match_mode"] = _matchMode, ["auto_next_end"] = _autoNextEnd,
                ["auto_next_end_delay"] = _autoNextEndDelay, ["enforce_no_tick"] = _enforceNoTick,
            };
        }

        private void SendState(string reason, bool keep = false) =>
            Send(new JObject { ["type"] = "state", ["reason"] = reason, ["state"] = StateJson() }, keep);

        private void SendError(string msg)
        {
            Debug.LogWarning("[CurlingBridge] " + msg);
            Send(new JObject { ["type"] = "error", ["msg"] = msg });
        }

        /// <summary>Send to the engine. With <paramref name="keep"/>, a record of the game (a stone in the
        /// hack, a delivery, a result) that could not be sent because the engine is away is kept and sent,
        /// marked "replayed", when it connects again; other messages are dropped as before.</summary>
        private void Send(JObject o, bool keep = false)
        {
            if (_net != null && _net.Connected) { _net.Send(o.ToString(Formatting.None)); return; }
            if (!keep) return;
            o["replayed"] = true;
            if (_outbox.Count >= OutboxMax) _outbox.Dequeue();
            _outbox.Enqueue(o.ToString(Formatting.None));
        }

        private void FlushOutbox()
        {
            while (_outbox.Count > 0 && _net != null && _net.Connected) _net.Send(_outbox.Dequeue());
        }

        private static string TeamName(int t) => t == 0 ? "Yellow" : t == 1 ? "Blue" : "?";

        // ------------------------------------------------------------------ commands

        private void DrainInbox()
        {
            if (_net == null) return;
            int budget = 64;
            while (budget-- > 0 && _net.Inbox.TryDequeue(out var line))
            {
                JObject m;
                try { m = JObject.Parse(line); }
                catch (Exception e) { SendError("bad json: " + e.Message); continue; }
                try { HandleCommand(m); }
                catch (Exception e)
                {
                    var inner = e is System.Reflection.TargetInvocationException && e.InnerException != null ? e.InnerException : e;
                    SendError(((string)m["cmd"] ?? "?") + " failed: " + inner.GetType().Name + ": " + inner.Message);
                    Debug.LogError("[CurlingBridge] " + e);
                }
            }
        }

        private void HandleCommand(JObject m)
        {
            string cmd = (string)m["cmd"] ?? "";
            switch (cmd)
            {
                case "__connected":
                    Send(new JObject
                    {
                        ["type"] = "hello", ["protocol"] = ProtocolVersion, ["unity"] = Application.unityVersion,
                        ["batchmode"] = Application.isBatchMode, ["game_started"] = _g.StartPanelHidden,
                    });
                    FlushOutbox();      // what happened while the engine was away, oldest first
                    if (_g.HasGame) SendState("connected");
                    // a no-tick violation the engine has not answered (it restarted): without this the
                    // AI never chose and THROW stayed locked
                    if (_r7Pending != null && _r7Pending.Msg != null) Send(_r7Pending.Msg);
                    if (_awaitingTurnId >= 0) { SendTurn(); _status = "AI is thinking…"; }
                    break;
                case "__disconnected":
                    _status = "AI engine disconnected";
                    break;
                case "ping":
                    Send(new JObject { ["type"] = "pong", ["t"] = m["t"] });
                    break;
                case "get_state":
                    SendState("request");
                    break;
                case "get_options":
                    Send(OptionsJson());
                    break;
                case "config":
                    ApplyConfig(m);
                    Send(new JObject { ["type"] = "config_ok", ["config"] = ConfigJson() });
                    break;
                case "start_game":
                    StartGame(m);
                    break;
                case "play":
                    OnPlay(m);
                    break;
                case "sweep_model":
                    _sweepK = (float)m["k"];
                    if (m["m"] is JArray mm && mm.Count == 2) { _sweepM[0] = (float)mm[0]; _sweepM[1] = (float)mm[1]; }
                    break;
                case "show_call":
                    if (RockReadyInHack() && !DeliveryLocked()) { ApplyCallJson(m); HoldCall(); }
                    break;
                case "deliver":   // throw the current controls for a non-AI team (testing / remote)
                    if (RockReadyInHack() && !DeliveryLocked()) _g.Deliver();
                    else SendError("deliver refused (AI turn or no rock ready)");
                    break;
                case "intent":
                    if (RockReadyInHack()) { ShowIntentMarker((float)m["x"], (float)m["y"]); _intentKey = _turnKey; }
                    break;
                case "sweep":
                    _g.SetSweeping((int)m["team"], (bool)m["on"]);
                    break;
                case "banner":
                    _banner = (string)m["text"] ?? "";
                    break;
                case "coach":
                    _coach = (string)m["text"] ?? "";
                    _coachPanel = null;
                    break;
                case "panel":
                    var panel = Panel.Parse(m);
                    if ((string)m["slot"] == "ai") _aiPanel = panel;
                    else { _coachPanel = panel; _coach = ""; }
                    break;
                case "status":
                    _status = (string)m["text"] ?? "";
                    break;
                case "overlay":     // fold / size / show the coach overlay (tests; the keys do it in play)
                    if (m["collapsed"] != null) _collapsed = (bool)m["collapsed"];
                    if (m["visible"] != null) _overlayVisible = (bool)m["visible"];
                    if (m["scale"] != null) SetUiScale((float)m["scale"], false);
                    if (m["hide_while_moving"] != null) _hideWhileMoving = (bool)m["hide_while_moving"];
                    if (m["peek"] != null) _asidePeek = (bool)m["peek"];     // as M or O mid-throw
                    break;
                case "timescale":
                    Time.timeScale = (float)m["value"];
                    break;
                case "next_end":
                    if (_g.HasGame && _g.EndComplete) Refl.Call(_g.GC, "NextEnd");
                    break;
                case "r7_choice":
                    ApplyR7Choice(string.Equals((string)m["choice"], "restore", StringComparison.OrdinalIgnoreCase));
                    break;
                case "place_stones":
                    PlaceStones(m);
                    break;
                case "drill_setup":
                    DrillSetup(m);
                    break;
                case "cloud":
                    ShowCloud(m);
                    break;
                case "undo":
                    DoUndo();
                    break;
                case "overlay_click":  // testing: press an overlay button (hint, lock_call, r7_restore, r7_leave)
                    _guiClick = (string)m["name"];
                    break;
                case "click_button":   // testing: press one of the game's own buttons as a user would
                    ClickButton((string)m["name"]);
                    break;
                case "screenshot":
                    // the client names the file: pictures only, so the port can't be used to overwrite others
                    var shotPath = (string)m["path"] ?? "";
                    if (shotPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase)) ScreenCapture.CaptureScreenshot(shotPath);
                    else SendError("screenshot: the path must end in .png");
                    break;
                case "quit":
                    Application.Quit();
                    break;
                default:
                    SendError("unknown cmd '" + cmd + "'");
                    break;
            }
        }

        private void ApplyConfig(JObject m)
        {
            if (m["ai_teams"] is JArray a) { _aiTeams.Clear(); foreach (var v in a) _aiTeams.Add((int)v); }
            if (m["auto_sweep_teams"] is JArray b) { _autoSweepTeams.Clear(); foreach (var v in b) _autoSweepTeams.Add((int)v); }
            if (m["display_delay"] != null) _displayDelay = (float)m["display_delay"];
            if (m["match_mode"] != null) _matchMode = (bool)m["match_mode"];
            if (m["auto_next_end"] != null) _autoNextEnd = (bool)m["auto_next_end"];
            if (m["auto_next_end_delay"] != null) _autoNextEndDelay = (float)m["auto_next_end_delay"];
            if (m["enforce_no_tick"] != null) _enforceNoTick = (bool)m["enforce_no_tick"];
            if (m["overlay"] != null) _overlayVisible = (bool)m["overlay"];
            if (m["drill_mode"] != null) _drillMode = (bool)m["drill_mode"];
            if (_g.HasGame && RockReadyInHack() && !_deliveredThisTurn && _awaitingTurnId < 0
                && _pendingPlay == null && _r7Pending == null)
            {
                BeginTurnIfAi();
            }
        }

        private void StartGame(JObject m)
        {
            if (_g.StartPanelHidden) { SendError("game already started"); return; }
            if (m["skills"] is JArray skills)
            {
                for (int t = 0; t < 2; t++)
                {
                    var s = (JArray)skills[t];
                    SetDropdown("DropdownThrower" + (t + 1) + "Line2Sigma", (int)s[0]);
                    SetDropdown("DropdownThrower" + (t + 1) + "Weight2Sigma", (int)s[1]);
                    SetDropdown("DropdownSweeper" + (t + 1) + "Strength", (int)s[2]);
                }
            }
            if (m["ice"] is JArray ice)
            {
                SetDropdown("DropdownFeetOfCurl", (int)ice[0]);
                SetDropdown("DropdownSecondsHogToHog", (int)ice[1]);
                SetDropdown("DropdownSecondsSplitTime", (int)ice[2]);
                SetDropdown("DropdownTypeOfSplitTime", (int)ice[3]);
            }
            var scenario = (string)m["scenario"];
            if (!string.IsNullOrEmpty(scenario)) SetScenarioText(scenario);
            _turnKey = int.MinValue;
            _reportedEnd = -1;
            _reportedShots = -1;
            _reportedEndResult = -1;
            _reportedGameOver = false;
            _thrownCalls.Clear();
            Refl.Call(_g.GC, "StartGame");
            Send(new JObject { ["type"] = "game_started" });
        }

        private static void SetDropdown(string name, int value)
        {
            var go = GameObject.Find(name);
            if (go == null) throw new Exception("dropdown not found: " + name);
            var dd = go.GetComponent<Dropdown>();
            dd.value = Mathf.Clamp(value, 0, Mathf.Max(0, dd.options.Count - 1));
        }

        private static void SetScenarioText(string text)
        {
            var go = GameObject.Find("InputFieldImportScenario");
            if (go == null) throw new Exception("scenario input not found");
            var input = go.GetComponent<InputField>();
            if (input != null) input.text = text;
            // ImportScenario.Save reads the first child Text component; set them all.
            foreach (var t in go.GetComponentsInChildren<Text>(true)) t.text = text;
        }

        private void PlaceStones(JObject m)
        {
            if (_g.RocksMoving) { SendError("rocks are moving"); return; }
            var rocks = _g.Game.rocks;
            var hack = _g.Rock;
            foreach (var tok in (JArray)m["stones"])
            {
                var s = (JObject)tok;
                var r = rocks[(int)s["team"], (int)s["n"]];
                if (r == hack) { SendError("cannot move the rock in the hack"); continue; }
                r.DisableCollider();
                if (s["out"] != null && (bool)s["out"]) r.PlaceInStorage();
                else r.MoveToPosition(new Vector3((float)s["x"], (float)s["y"], -0.17f), "P");
            }
            for (int t = 0; t < 2; t++)
                for (int n = 0; n < 8; n++)
                {
                    var r = rocks[t, n];
                    if (r != hack && r.IsInPlay()) r.EnableCollider();
                }
            if (_g.ShotIndex > 0) _g.Game.ResaveRockPositionsAfterRepositioning();
            _g.Game.SetFreeGuards();
            SendState("stones_placed");
        }

        /// <summary>Set up a drill: go back to the first stone of the end, then place every stone
        /// thrown before the drill shot as if thrown (the game's own scenario-import path), in
        /// delivery order. "stones": [[x, y] or null (out of play)] for shots 0 .. s-1.</summary>
        private void DrillSetup(JObject m)
        {
            if (!_g.HasGame || !_g.StartPanelHidden) { SendError("drill_setup: start a game first"); return; }
            if (_g.RocksMoving) { SendError("drill_setup: rocks are moving"); return; }
            var stones = (JArray)m["stones"];
            if (stones == null || stones.Count > 15) { SendError("drill_setup: 0-15 stones"); return; }
            StopSweepPlan();
            _pendingPlay = null;
            _awaitingTurnId = -1;
            _r7Pending = null;
            for (int guard = 0; _g.ShotIndex > 0 && guard < 20; guard++) Refl.Call(_g.GC, "Undo");
            if (_g.ShotIndex != 0) { SendError("drill_setup: could not go back to the first stone"); return; }
            foreach (var tok in stones)
            {
                var p = tok == null || tok.Type == JTokenType.Null
                    ? new Vector3(0f, -7f, -0.17f)
                    : new Vector3((float)tok[0], (float)tok[1], -0.17f);
                _g.GC.PlaceRockManually(p, true);
            }
            _g.Game.SetFreeGuards();
            _turnKey = int.MinValue;
            _reportedEnd = _g.EndIndex;
            _reportedShots = _g.ShotIndex - 1;
            _deliveredThisTurn = false;
            _thrownCalls.Clear();      // calls thrown in an earlier drill are not this position's
            _restoreFrames = 0;
            _coachPanel = null;
            // MoveToPosition lands on the transform at the next physics step: wait a few frames so the
            // state doesn't still show the old hack rock in the hack.
            _drillReadyAt = Time.unscaledTime + 0.25f;
        }

        /// <summary>Testing: press a game button the way a mouse click would (only when it is shown
        /// and interactable, so match mode's locks apply), and report whether it went through.</summary>
        private void ClickButton(string name)
        {
            Button btn = null;
            foreach (var b in Resources.FindObjectsOfTypeAll<Button>())
                if (b != null && b.gameObject.scene.IsValid() && b.gameObject.name == name) { btn = b; break; }
            bool ok = btn != null && btn.gameObject.activeInHierarchy && btn.interactable;
            if (ok) btn.onClick.Invoke();
            Send(new JObject
            {
                ["type"] = "clicked", ["name"] = name, ["found"] = btn != null, ["ok"] = ok,
                ["interactable"] = btn != null && btn.interactable,
            });
        }

        private void DoUndo()
        {
            if (!_g.HasGame || _g.RocksMoving || _g.ShotIndex <= 0) { SendError("cannot undo now"); return; }
            StopSweepPlan();
            _pendingPlay = null;
            _awaitingTurnId = -1;
            _r7Pending = null;
            Refl.Call(_g.GC, "Undo");
            _turnKey = int.MinValue;   // the same rock is back in the hack: treat as a new turn
            RewindReports();           // its result, and the end's if that was its last stone, are reported again
            SendState("undone");
        }

        private JObject OptionsJson()
        {
            var o = new JObject { ["type"] = "options" };
            var names = new[]
            {
                "DropdownWeight", "DropdownWeightTolerance", "DropdownLineTolerance", "DropdownFeetOfCurl",
                "DropdownSecondsHogToHog", "DropdownSecondsSplitTime", "DropdownTypeOfSplitTime",
                "DropdownTeam1Skill", "DropdownThrower1Line2Sigma", "DropdownThrower1Weight2Sigma",
                "DropdownSweeper1Strength", "DropdownTeam2Skill", "DropdownThrower2Line2Sigma",
                "DropdownThrower2Weight2Sigma", "DropdownSweeper2Strength",
            };
            foreach (var n in names)
            {
                var go = GameObject.Find(n);
                if (go == null) { o[n] = null; continue; }
                var dd = go.GetComponent<Dropdown>();
                var arr = new JArray();
                foreach (var opt in dd.options) arr.Add(opt.text);
                o[n] = new JObject { ["value"] = dd.value, ["options"] = arr };
            }
            return o;
        }

        // ------------------------------------------------------------------ match mode / input

        private void EnforceMatchMode()
        {
            // Undo is left on: taking your own stone back (a retake) is how you practise a call twice.
            // GameObject.Find only sees active objects, so a button hidden when this first ran used to
            // stay unlocked for the whole session: search every Button (hidden ones too) and retry
            // until all of them are found.
            if (_matchLocked == null || _matchLocked.Length < MatchLockedNames.Length)
            {
                var list = new List<Button>();
                foreach (var b in Resources.FindObjectsOfTypeAll<Button>())
                    if (b != null && b.gameObject.scene.IsValid() && Array.IndexOf(MatchLockedNames, b.gameObject.name) >= 0)
                        list.Add(b);
                _matchLocked = list.ToArray();
            }
            foreach (var b in _matchLocked)
                if (b != null) b.interactable = false;
            if (Rock.IsDragAndDroppable(false)) Rock.SetDragAndDroppable(false);
        }

        private void HandleHotkeys()
        {
            // Letters the game doesn't use (G, L, O); F1-F3 also work, but on a Mac keyboard
            // they are brightness / Mission Control unless fn is held.
            if (Input.GetKeyDown(KeyCode.G) || Input.GetKeyDown(KeyCode.F1)) SendUi("hint");
            if (Input.GetKeyDown(KeyCode.L) || Input.GetKeyDown(KeyCode.F2)) SendUi("lock_call");
            // while it's aside for moving stones, O and M first bring it back for this throw
            if (Input.GetKeyDown(KeyCode.O) || Input.GetKeyDown(KeyCode.F3))
            {
                if (_aside) { _asidePeek = true; _overlayVisible = true; }
                else _overlayVisible = !_overlayVisible;
            }
            if (Input.GetKeyDown(KeyCode.M))      // M, comma and period: free in the game
            {
                if (_aside) _asidePeek = true;
                else _collapsed = !_collapsed;
                _overlayVisible = true;
            }
            // Overlay size: , and . (the < and > keys). It was [ and ] until 2026-12-17, but the game
            // moves the broom with those (KeyboardInputs.UpdateBroom), a tenth of an inch per frame held.
            if (Input.GetKeyDown(KeyCode.Comma)) SetUiScale(_uiUser - 0.1f, true);
            if (Input.GetKeyDown(KeyCode.Period)) SetUiScale(_uiUser + 0.1f, true);
            if (Input.GetKeyDown(KeyCode.X))
            {
                if (_cloud != null && _cloud.activeSelf) _cloud.SetActive(false);
                else SendUi("cloud");
            }
            if (_drillMode && Input.GetKeyDown(KeyCode.R)) SendUi("retry_drill");
            if (_drillMode && Input.GetKeyDown(KeyCode.J)) SendUi("next_drill");
            // Target marking. The game moves the broom on a quick LEFT click on the ice
            // (DragSheet.MoveBroom), so right-click is the clean gesture; Option-click also works
            // and the broom/handle are put back afterwards.
            // (not through the overlay: a right-click on a card marked the ice underneath it)
            bool onOverlay = PointerOverOverlay();
            if (Input.GetMouseButtonDown(1) && !onOverlay) SetIntentFromMouse();
            bool alt = Input.GetKey(KeyCode.LeftAlt) || Input.GetKey(KeyCode.RightAlt);
            if (alt && Input.GetMouseButtonDown(0) && !onOverlay && SetIntentFromMouse())
            {
                _restoreBroom = _g.Broom.transform.position;
                _restoreCw = _g.Handle.isCW();
                _restoreFrames = -1;   // armed: start restoring when the button is released
            }
            if (_restoreFrames == -1 && Input.GetMouseButtonUp(0)) _restoreFrames = 4;
        }

        private Vector3 _restoreBroom;
        private bool _restoreCw;
        private int _restoreFrames;

        // IMGUI clicks don't block Unity's OnMouse* raycasts, so a click on an overlay button
        // would also reach whatever is on the ice under it. While the pointer is over the overlay:
        //  - DragSheet is paused (as the game's own slider handler does), so the click doesn't move the
        //    broom. Every frame, not once: a stone's or the broom's own OnMouseUp and the sliders
        //    un-pause it behind our back, after which the next overlay click went through.
        //  - no camera sends OnMouse* events at all (Camera.eventMask), so the broom and the stones,
        //    which take clicks and drags themselves, can't be dragged through the overlay either
        //    (dragging the size grip above the broom moved the broom).
        // Both are put back as soon as the pointer is off the overlay with the button up.
        private Rect _overlayRect;
        private DragSheet _dragSheet;
        private bool _shielding;
        private readonly Dictionary<Camera, int> _eventMasks = new Dictionary<Camera, int>();
        private Camera[] _cameras = new Camera[16];

        private bool PointerOverOverlay()
        {
            var m = Input.mousePosition;
            return _overlayRect.Contains(new Vector2(m.x, Screen.height - m.y));
        }

        private void GuardSheetClicks()
        {
            if (_dragSheet == null) _dragSheet = FindObjectOfType<DragSheet>();
            if (PointerOverOverlay())
            {
                if (_dragSheet != null) _dragSheet.Pause();
                if (_cameras.Length < Camera.allCamerasCount) _cameras = new Camera[Camera.allCamerasCount + 4];
                int n = Camera.GetAllCameras(_cameras);     // the enabled ones (a view change enables another)
                for (int i = 0; i < n; i++)
                {
                    var cam = _cameras[i];
                    if (cam == null || cam.eventMask == 0) continue;
                    _eventMasks[cam] = cam.eventMask;
                    cam.eventMask = 0;
                }
                _shielding = true;
            }
            else if (_shielding && !Input.GetMouseButton(0))
            {
                if (_dragSheet != null) _dragSheet.Unpause();
                foreach (var kv in _eventMasks)
                    if (kv.Key != null) kv.Key.eventMask = kv.Value;
                _eventMasks.Clear();
                _shielding = false;
            }
        }

        /// <summary>Put the broom and handle back while a hold runs (HoldCall, or after an Option-click
        /// on the ice). A click of yours on the ice during those frames wins.</summary>
        private void HoldBroom()
        {
            if (_restoreFrames <= 0) return;
            if (Input.GetMouseButtonDown(0) && !PointerOverOverlay()) { _restoreFrames = 0; return; }
            _restoreFrames--;
            var b = _g.Broom;
            if (b.transform.position != _restoreBroom) b.transform.position = _restoreBroom;
            if (_g.Handle.isCW() != _restoreCw) { if (_restoreCw) _g.Handle.CW(); else _g.Handle.CCW(); }
        }

        // ------------------------------------------------------------------ intent target (Option-click)

        private GameObject _intentMarker;
        private int _intentKey = int.MinValue;

        private static Camera ActiveCamera()
        {
            Camera best = null;
            foreach (var c in Camera.allCameras)
                if (c.enabled && (best == null || c.depth > best.depth)) best = c;
            return best;
        }

        private bool SetIntentFromMouse()
        {
            var cam = ActiveCamera();
            if (cam == null || !RockReadyInHack() || DeliveryLocked()) return false;
            var ray = cam.ScreenPointToRay(Input.mousePosition);
            var plane = new Plane(Vector3.forward, Vector3.zero);
            if (!plane.Raycast(ray, out float enter)) return false;
            var p = ray.GetPoint(enter);
            if (p.y < -8f || p.y > 30f || Mathf.Abs(p.x) > 7f) return false;
            ShowIntentMarker(p.x, p.y);
            _intentKey = _turnKey;
            Send(new JObject { ["type"] = "intent", ["x"] = p.x, ["y"] = p.y, ["end"] = _g.EndIndex, ["shot"] = _g.ShotIndex });
            _coach = $"Target marked ({p.x:0.0}, {p.y:0.0}). Throw, and the coach will compare your broom and weight with the ideal call for it.";
            return true;
        }

        private void ShowIntentMarker(float x, float y)
        {
            if (_intentMarker == null)
            {
                _intentMarker = new GameObject("CurlingBridgeIntent");
                var lr = _intentMarker.AddComponent<LineRenderer>();
                lr.material = new Material(Shader.Find("Sprites/Default"));
                lr.startColor = lr.endColor = new Color(1f, 0.2f, 0.9f, 0.9f);
                lr.startWidth = lr.endWidth = 0.06f;
                lr.positionCount = 38;
                lr.useWorldSpace = true;
            }
            var l = _intentMarker.GetComponent<LineRenderer>();
            for (int i = 0; i < 38; i++)
            {
                float a = Mathf.PI * 2f * i / 36f;
                l.SetPosition(i, new Vector3(x + 0.5f * Mathf.Cos(a), y + 0.5f * Mathf.Sin(a), -0.02f));
            }
            _intentMarker.SetActive(true);
        }

        private void HideIntentMarkerIfStale()
        {
            if (_intentMarker != null && _intentMarker.activeSelf && _intentKey != _turnKey) _intentMarker.SetActive(false);
            if (_cloud != null && _cloud.activeSelf && (_cloudKey != _turnKey || (_g.Rock != null && _g.Rock.IsMoving())))
                _cloud.SetActive(false);
        }

        // ------------------------------------------------------------------ outcome cloud
        private GameObject _cloud;
        private int _cloudKey = int.MinValue;

        /// <summary>"cloud": one small disc per simulated throw ([x, y, colour index]), drawn on the ice
        /// as a single vertex-coloured mesh; hidden when the turn changes or the rock is thrown.</summary>
        private void ShowCloud(JObject m)
        {
            var palette = new List<Color>();
            if (m["colors"] is JArray cols)
                foreach (var c in cols)
                {
                    if (!ColorUtility.TryParseHtmlString((string)c, out var col)) col = Color.white;
                    col.a = 0.8f;
                    palette.Add(col);
                }
            if (_cloud == null)
            {
                _cloud = new GameObject("CurlingBridgeCloud");
                _cloud.AddComponent<MeshFilter>().mesh = new Mesh();
                _cloud.AddComponent<MeshRenderer>().material = new Material(Shader.Find("Sprites/Default"));
            }
            const int seg = 8;
            const float r = 0.13f;
            var verts = new List<Vector3>();
            var colors = new List<Color>();
            var tris = new List<int>();
            foreach (var t in (JArray)m["points"])
            {
                float x = (float)t[0], y = (float)t[1];
                int ci = (int)t[2];
                var col = ci >= 0 && ci < palette.Count ? palette[ci] : Color.white;
                int c0 = verts.Count;
                verts.Add(new Vector3(x, y, -0.03f));
                colors.Add(col);
                for (int i = 0; i < seg; i++)
                {
                    float a = Mathf.PI * 2f * i / seg;
                    verts.Add(new Vector3(x + r * Mathf.Cos(a), y + r * Mathf.Sin(a), -0.03f));
                    colors.Add(col);
                }
                for (int i = 0; i < seg; i++)
                {
                    tris.Add(c0);
                    tris.Add(c0 + 1 + i);
                    tris.Add(c0 + 1 + (i + 1) % seg);
                }
            }
            var mesh = _cloud.GetComponent<MeshFilter>().mesh;
            mesh.Clear();
            mesh.SetVertices(verts);
            mesh.SetColors(colors);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateBounds();
            _cloud.SetActive(true);
            _cloudKey = _turnKey;
        }

        private void SendUi(string action)
        {
            if (_net == null || !_net.Connected) { _coach = "The AI engine is not connected."; _coachPanel = null; return; }
            Send(new JObject { ["type"] = "ui", ["action"] = action, ["controls"] = ControlsJson(), ["state"] = StateJson() });
            _coach = "";
            _collapsed = false;
            _overlayVisible = true;
            if (_aside) _asidePeek = true;      // you asked for it mid-throw: show it now
            if (action == "hint") _coachPanel = new Panel { Title = "Finding the best calls…" };
            if (action == "lock_call") _coachPanel = new Panel { Title = "Grading your call…" };
            if (action == "next_drill" || action == "retry_drill") _coachPanel = new Panel { Title = "Setting up the drill…" };
            if (action == "cloud") _coachPanel = new Panel { Title = "Throwing your call 120 times…" };
        }

        // sweep model sent by the engine ("sweep_model"): friction k, sweep multiplier per team
        private float _sweepK = -1f;
        private readonly float[] _sweepM = { -1f, -1f };
        private float SweepM(int team) => team >= 0 && team < 2 ? _sweepM[team] : -1f;

        private Panel _aiPanel, _coachPanel;
        private const string LoadedPrefix = "<color=#7ee787>";

        /// <summary>A coach card was clicked: load its call into the game's Shot Call controls
        /// (broom, weight, tolerances, handle), exactly as the AI sets its own, without throwing.</summary>
        private void ApplyCard(Panel.Card c)
        {
            var panel = _coachPanel;
            if (panel == null || c.Apply == null) return;
            if (!RockReadyInHack() || DeliveryLocked())
            {
                panel.Note = "<color=#f0883e>Can't load a call right now: wait until it's your shot.</color>";
                return;
            }
            ApplyCallJson(c.Apply);
            HoldCall();     // as loaded: the game would set the handle to the broom side's default a frame later
            string name = string.IsNullOrEmpty(c.Name) ? "that call" : "\u201c" + c.Name + "\u201d";
            panel.Note = LoadedPrefix + "Loaded " + name + " into your controls.</color> Check the broom on the ice, then THROW.";
            Send(new JObject { ["type"] = "applied", ["name"] = c.Name, ["call"] = c.Apply });   // for the game log
        }
        /// <summary>An overlay button was pressed: run its action when this GUI pass is over.</summary>
        private void AfterGui(Action a)
        {
            if (GuiImmediate) a(); else _afterGui.Add(a);
        }

        /// <summary>True once, in a pass that is not the layout pass, when the test command
        /// "overlay_click" named this button.</summary>
        private bool GuiClick(string name)
        {
            if (_guiClick != name || Event.current.type == EventType.Layout) return false;
            _guiClick = null;
            return true;
        }

        private void RunAfterGui()
        {
            if (_afterGui.Count == 0) return;
            var todo = _afterGui.ToArray();
            _afterGui.Clear();
            foreach (var a in todo)
            {
                try { a(); }
                catch (Exception e) { Debug.LogError("[CurlingBridge] overlay action failed: " + e); }
            }
        }

        private readonly PanelView _view = new PanelView();
        private GUIStyle _hint, _grip;
        private Vector2 _scroll;
        private float _bodyTop = 120f, _bodyHeight;
        private float _maxBodyNow = 120f;      // decided on a Layout event, reused by the event it lays out
        private bool _scrollsNow;

        // ------------------------------------------------------------------ overlay

        private void EnsureStyles()
        {
            if (_box != null) return;
            var bg = new Texture2D(1, 1);
            bg.SetPixel(0, 0, new Color(0.05f, 0.07f, 0.10f, 0.86f));
            bg.Apply();
            _box = new GUIStyle(GUI.skin.box) { padding = new RectOffset(12, 12, 10, 10) };
            _box.normal.background = bg;
            _title = new GUIStyle(GUI.skin.label) { fontSize = 14, fontStyle = FontStyle.Bold, richText = true };
            _title.normal.textColor = new Color(0.85f, 0.92f, 1f);
            _bannerStyle = new GUIStyle(GUI.skin.label) { fontSize = 15, fontStyle = FontStyle.Bold, wordWrap = true, richText = true };
            _bannerStyle.normal.textColor = new Color(1f, 0.86f, 0.35f);
            _text = new GUIStyle(GUI.skin.label) { fontSize = 13, wordWrap = true, richText = true };
            _text.normal.textColor = new Color(0.92f, 0.94f, 0.96f);
            _hint = new GUIStyle(GUI.skin.label) { fontSize = 11, wordWrap = true, richText = true, alignment = TextAnchor.MiddleRight };
            _hint.normal.textColor = new Color(0.55f, 0.6f, 0.66f);
            _grip = new GUIStyle(GUI.skin.label) { fontSize = 17, richText = true, alignment = TextAnchor.MiddleCenter };
        }

        // Overlay scale: the game's own UI scales with the window, IMGUI does not, so scale it
        // to the window height (1.0 at 900 px), times a user factor set with the A-/A+ buttons.
        private float _uiUser = 1f;
        private float UiScale => Mathf.Max(0.6f, Screen.height / 900f) * _uiUser;

        private void SetUiScale(float v, bool save)
        {
            _uiUser = Mathf.Clamp(v, 0.6f, 1.8f);
            if (!save) return;
            PlayerPrefs.SetFloat(PrefScale, _uiUser);
            PlayerPrefs.Save();
        }

        /// <summary>Drag the corner grip to size the overlay (saved when you let go).</summary>
        private void HandleResize(Rect grip, float widthPx, int id)
        {
            var e = Event.current;
            switch (e.GetTypeForControl(id))
            {
                case EventType.MouseDown:
                    if (grip.Contains(e.mousePosition))
                    {
                        GUIUtility.hotControl = id;
                        _resizeMouseX0 = Input.mousePosition.x;
                        _resizeScale0 = _uiUser;
                        _resizeWidth0 = Mathf.Max(100f, widthPx);
                        e.Use();
                    }
                    break;
                case EventType.MouseDrag:
                    if (GUIUtility.hotControl == id)
                    {
                        float k = Mathf.Max(0.3f, (_resizeWidth0 + Input.mousePosition.x - _resizeMouseX0) / _resizeWidth0);
                        SetUiScale(_resizeScale0 * k, false);
                        e.Use();
                    }
                    break;
                case EventType.MouseUp:
                    if (GUIUtility.hotControl == id)
                    {
                        GUIUtility.hotControl = 0;
                        SetUiScale(_uiUser, true);
                        e.Use();
                    }
                    break;
            }
        }

        private static readonly int GripHint = "CurlingBridgeGrip".GetHashCode();
        private const string FoldLabel = " fold between turns", HideLabel = " hide while stones move";
        private static float SwitchWidth(string label) =>
            GUI.skin.toggle.CalcSize(new GUIContent(label)).x + GUI.skin.toggle.margin.horizontal;

        /// <summary>The overlay's two saved switches: fold at each new turn, step aside while stones move.</summary>
        private void DrawSwitches()
        {
            bool fold = GUILayout.Toggle(_autoFold, FoldLabel);
            if (fold != _autoFold)
            {
                _autoFold = fold;
                PlayerPrefs.SetInt(PrefAutoFold, fold ? 1 : 0);
                PlayerPrefs.Save();
            }
            bool hide = GUILayout.Toggle(_hideWhileMoving, HideLabel);
            if (hide != _hideWhileMoving)
            {
                _hideWhileMoving = hide;
                PlayerPrefs.SetInt(PrefHideMoving, hide ? 1 : 0);
                PlayerPrefs.Save();
            }
        }

        private void OnGUI()
        {
            if (_g == null) return;
            if (_aside && _g.HasGame) return;   // stones are moving: keep the sheet clear (M or O brings it back)
            EnsureStyles();
            if (_view.OnApply == null) _view.OnApply = c => AfterGui(() => ApplyCard(c));
            if (_view.OnAction == null) _view.OnAction = a => AfterGui(() => SendUi(a));
            // The size grip's control id, taken before anything that comes and goes: taken after the
            // cards, it changed when they did, and a drag in progress lost its grip.
            int gripId = GUIUtility.GetControlID(GripHint, FocusType.Passive);
            float s = UiScale;
            var oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity, new Vector3(s, s, 1f));
            float sw = Screen.width / s, sh = Screen.height / s;
            // Top centre, between the game's own left panel (shot call, broom; ~16% of the width)
            // and its right panel (views, speed, THROW button; from ~85%), so no game control is covered.
            float left = sw * 0.162f;
            bool folded = _collapsed || !_g.HasGame;      // the start screen has nothing to coach: just the bar
            if (!_overlayVisible)
            {
                var small = new Rect(left, 8, 120, 26);
                if (Event.current.type == EventType.Repaint) _overlayRect = new Rect(small.x * s, small.y * s, small.width * s, small.height * s);
                if (GUI.Button(small, "AI coach (O)")) _overlayVisible = true;
                GUI.matrix = oldMatrix;
                return;
            }
            float w = Mathf.Clamp(sw * 0.845f - left - 8f, 360f, 560f);
            // as tall as the screen allows above the bottom strip (scoreboard, clocks, delivery slider),
            // so a full hint panel (three cards with end-odds tiles) isn't cut off on a 900 px window
            float areaH = Mathf.Max(sh * 0.8f, sh - 92f);
            GUILayout.BeginArea(new Rect(left, 8f, w, areaH));
            GUILayout.BeginVertical(_box);
            GUILayout.BeginHorizontal();
            bool online = _net != null && _net.Connected;
            var titleC = new GUIContent((online ? "<color=#3fb950>●</color> " : "<color=#f85149>●</color> ") + "Curling AI coach");
            GUILayout.Label(titleC, _title);
            GUILayout.FlexibleSpace();
            // the two switches sit in the title row when they fit, else on a row of their own
            bool switchesInTitle = !folded
                && _title.CalcSize(titleC).x + SwitchWidth(FoldLabel) + SwitchWidth(HideLabel) + 2 * 34f + 24f <= w - 24f;
            if (switchesInTitle) { DrawSwitches(); GUILayout.Space(8f); }
            if (GUILayout.Button("A−", GUILayout.Width(30))) SetUiScale(_uiUser - 0.1f, true);
            if (GUILayout.Button("A+", GUILayout.Width(30))) SetUiScale(_uiUser + 0.1f, true);
            GUILayout.EndHorizontal();
            if (!folded && !switchesInTitle)
            {
                GUILayout.BeginHorizontal();
                DrawSwitches();
                GUILayout.FlexibleSpace();
                GUILayout.EndHorizontal();
            }
            if (!string.IsNullOrEmpty(_status)) GUILayout.Label(_status, _text);
            if (folded)
            {
                // folded: one line for the AI's call, one for coach cards waiting to be read
                if (_aiPanel != null && _aiPanel.Cards.Count > 0) _view.DrawSummary(_aiPanel);
                else if (!string.IsNullOrEmpty(_banner)) GUILayout.Label(_banner, _text);
                string waiting = _coachPanel != null && !string.IsNullOrEmpty(_coachPanel.Title) ? _coachPanel.Title
                    : !string.IsNullOrEmpty(_coach) ? "a note" : null;
                if (waiting != null)
                    GUILayout.Label($"<color=#8b949e>Coach:</color> {waiting}  <color=#79c0ff>(M or More to read)</color>", _text);
            }
            else if (_aiPanel != null)
            {
                // while hint or grading cards are up, the AI's last call shrinks to one line so the cards fit
                if (_coachPanel != null && _coachPanel.Cards.Count > 0 && _aiPanel.Cards.Count > 0) _view.DrawSummary(_aiPanel);
                else _view.Draw(_aiPanel, compact: true);
            }
            else if (!string.IsNullOrEmpty(_banner)) GUILayout.Label(_banner, _bannerStyle);
            if (_r7Pending != null && !_aiTeams.Contains(_r7Pending.Victim))
            {
                GUILayout.Label("No-tick rule: a centre-line guard of yours was moved off the centre line. Your choice:", _text);
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Remove their stone + restore") || GuiClick("r7_restore")) AfterGui(() => ApplyR7Choice(true));
                if (GUILayout.Button("Leave as is") || GuiClick("r7_leave")) AfterGui(() => ApplyR7Choice(false));
                GUILayout.EndHorizontal();
            }
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Hint (G)", GUILayout.Height(26)) || GuiClick("hint")) AfterGui(() => SendUi("hint"));
            if (GUILayout.Button("Grade my call (L)", GUILayout.Height(26)) || GuiClick("lock_call")) AfterGui(() => SendUi("lock_call"));
            if (GUILayout.Button(folded ? "More (M)" : "Fold (M)", GUILayout.Height(26), GUILayout.Width(76)))
                _collapsed = !_collapsed;
            if (GUILayout.Button("Hide (O)", GUILayout.Height(26), GUILayout.Width(72))) _overlayVisible = false;
            GUILayout.Label("<color=#8b949e>↔</color>", _grip, GUILayout.Width(20), GUILayout.Height(26));   // drag to size
            Rect grip = GUILayoutUtility.GetLastRect();
            GUILayout.EndHorizontal();
            if (Event.current.type == EventType.Repaint) _bodyTop = grip.yMax;
            if (!folded)
            {
                // the cards scroll only when they're taller than the screen allows (a large size, a small
                // window): a scroll view fills all the height it may, so it is used only then. Whether it
                // is used is decided on the Layout event and kept for the event that Layout belongs to:
                // the two must build the same controls, and a repaint changes the measurements (_bodyTop
                // just above, _bodyHeight below) that the decision is made from.
                if (Event.current.type == EventType.Layout)
                {
                    _maxBodyNow = Mathf.Max(120f, areaH - _bodyTop - 30f);
                    _scrollsNow = _bodyHeight > _maxBodyNow + 1f;
                }
                float maxBody = _maxBodyNow;
                bool scrolls = _scrollsNow;
                if (scrolls)
                    _scroll = GUILayout.BeginScrollView(_scroll, false, false, GUIStyle.none, GUI.skin.verticalScrollbar,
                                                        GUIStyle.none, GUILayout.Height(maxBody));
                GUILayout.BeginVertical();
                if (_coachPanel != null) _view.Draw(_coachPanel, compact: false);
                else if (!string.IsNullOrEmpty(_coach)) GUILayout.Label(_coach, _text);
                else if (!DeliveryLocked())
                    GUILayout.Label("Your shot. Set your call, then press <b>L</b> to have it graded or <b>G</b> for the best options. "
                                    + "Right-click the ice to mark your target before you throw. <color=#8b949e><b>M</b> folds this "
                                    + "panel, and it hides while stones move; drag <b>↔</b> or press <b>,</b> <b>.</b> to size it.</color>", _text);
                GUILayout.EndVertical();
                if (Event.current.type == EventType.Repaint) _bodyHeight = GUILayoutUtility.GetLastRect().height;
                if (scrolls) GUILayout.EndScrollView();
            }
            else if (Event.current.type == EventType.Repaint) _bodyHeight = 0f;     // measured afresh when it opens
            GUILayout.EndVertical();
            HandleResize(grip, w * s, gripId);
            if (Event.current.type == EventType.Repaint)
            {
                // screen-pixel rect, for blocking clicks under the overlay
                var r = GUILayoutUtility.GetLastRect();
                _overlayRect = new Rect((left + r.x) * s, (8f + r.y) * s, r.width * s, r.height * s);
            }
            GUILayout.EndArea();
            GUI.matrix = oldMatrix;
            RunAfterGui();
        }
    }
}
