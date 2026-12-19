using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace CurlingBridge
{
    /// <summary>A coach panel sent by the engine: title, verdict, cards with bars, text lines.</summary>
    internal sealed class Panel
    {
        public string Title = "", Subtitle = "", Verdict = "";
        public string Note = "";            // set by the bridge, e.g. "Loaded … into your controls"
        public Color VerdictColor = Color.white;
        public readonly List<Card> Cards = new List<Card>();
        public readonly List<string> Lines = new List<string>();
        public readonly List<KeyValuePair<string, string>> Buttons = new List<KeyValuePair<string, string>>();  // label, ui action

        internal sealed class Card
        {
            public int Rank;
            public string Headline = "", Detail = "", Why = "", Tag = "", Name = "";
            public JObject Apply;      // the call's controls (broom, weight, handle, tolerances): click to load
            public bool Hover;         // pointer over the card (from the last repaint)
            public float Win = -1f, Make = -1f;
            public readonly List<Seg> Outcomes = new List<Seg>();
        }

        internal sealed class Seg
        {
            public string Label;
            public float P;
            public Color Color;
            public int Pct = -1;          // whole percent as the engine rounds it (-1: format P here)
            public bool HasD;             // difference from the card it is compared with
            public int D;                 // in whole points
            public string DColor = "#8b949e";
        }

        public static Panel Parse(JObject m)
        {
            var p = new Panel
            {
                Title = (string)m["title"] ?? "",
                Subtitle = (string)m["subtitle"] ?? "",
                Verdict = (string)m["verdict"] ?? "",
                VerdictColor = Hex((string)m["verdict_color"], Color.white),
                Note = (string)m["note"] ?? "",
            };
            if (m["cards"] is JArray cards)
            {
                foreach (var t in cards)
                {
                    var c = (JObject)t;
                    var card = new Card
                    {
                        Rank = c["rank"] != null ? (int)c["rank"] : 0,
                        Headline = (string)c["headline"] ?? "",
                        Detail = (string)c["detail"] ?? "",
                        Why = (string)c["why"] ?? "",
                        Tag = (string)c["tag"] ?? "",
                        Win = c["win"] != null ? (float)c["win"] : -1f,
                        Make = c["make"] != null ? (float)c["make"] : -1f,
                        Name = (string)c["name"] ?? "",
                        Apply = c["apply"] as JObject,
                    };
                    if (c["outcomes"] is JArray outs)
                        foreach (var o in outs)
                        {
                            var seg = new Seg
                            {
                                Label = (string)o["label"], P = (float)o["p"], Color = Hex((string)o["color"], Color.gray),
                            };
                            if (o["pct"] != null) seg.Pct = (int)o["pct"];
                            if (o["d"] != null)
                            {
                                seg.HasD = true;
                                seg.D = (int)o["d"];
                                seg.DColor = (string)o["dcolor"] ?? "#8b949e";
                            }
                            card.Outcomes.Add(seg);
                        }
                    p.Cards.Add(card);
                }
            }
            if (m["lines"] is JArray lines)
                foreach (var l in lines) p.Lines.Add((string)l);
            if (m["buttons"] is JArray buttons)
                foreach (var b in buttons)
                    p.Buttons.Add(new KeyValuePair<string, string>((string)b["label"] ?? "", (string)b["action"] ?? ""));
            return p;
        }

        private static Color Hex(string s, Color fallback)
        {
            return !string.IsNullOrEmpty(s) && ColorUtility.TryParseHtmlString(s, out var c) ? c : fallback;
        }
    }

    /// <summary>IMGUI drawing for coach panels (bars drawn with tinted white textures).</summary>
    internal sealed class PanelView
    {
        private GUIStyle _h1, _h2, _h2Line, _sub, _text, _small, _smallLine, _why, _card, _badge, _verdict;
        private GUIStyle _tileLabel, _tileValue;

        /// <summary>Called when a card that carries a call is clicked.</summary>
        public System.Action<Panel.Card> OnApply;
        /// <summary>Called with a button's ui action (e.g. "next_drill").</summary>
        public System.Action<string> OnAction;
        private static readonly Color Track = new Color(1f, 1f, 1f, 0.12f);
        private static readonly Color WinCol = new Color(0.25f, 0.73f, 0.31f);
        private static readonly Color MakeCol = new Color(0.35f, 0.62f, 0.98f);

        public void EnsureStyles()
        {
            if (_h1 != null) return;
            _h1 = new GUIStyle(GUI.skin.label) { fontSize = 16, fontStyle = FontStyle.Bold, wordWrap = true, richText = true };
            _h1.normal.textColor = new Color(0.95f, 0.97f, 1f);
            _h2 = new GUIStyle(GUI.skin.label) { fontSize = 15, fontStyle = FontStyle.Bold, wordWrap = true, richText = true };
            _h2.normal.textColor = new Color(1f, 1f, 1f);
            _sub = new GUIStyle(GUI.skin.label) { fontSize = 12, wordWrap = true, richText = true };
            _sub.normal.textColor = new Color(0.62f, 0.68f, 0.75f);
            _text = new GUIStyle(GUI.skin.label) { fontSize = 13, wordWrap = true, richText = true };
            _text.normal.textColor = new Color(0.9f, 0.92f, 0.95f);
            _small = new GUIStyle(GUI.skin.label) { fontSize = 12, wordWrap = true, richText = true };
            _small.normal.textColor = new Color(0.78f, 0.83f, 0.88f);
            // Word-wrapping labels in a row next to a flexible space get squeezed to their shortest
            // wrap width and the wrapped tail is clipped ("Medium centre guard" -> "Medium centre",
            // legend percentages lost). Text that shares a row uses these one-line styles instead.
            _h2Line = new GUIStyle(_h2) { wordWrap = false, clipping = TextClipping.Clip };
            _smallLine = new GUIStyle(_small) { wordWrap = false };
            _tileLabel = new GUIStyle(_small) { fontSize = 11, wordWrap = false, clipping = TextClipping.Clip };
            _tileLabel.normal.textColor = new Color(0.66f, 0.72f, 0.79f);
            _tileValue = new GUIStyle(_h2) { fontSize = 16, wordWrap = false, clipping = TextClipping.Clip };
            _why = new GUIStyle(_small) { fontStyle = FontStyle.Italic };
            _why.normal.textColor = new Color(0.98f, 0.86f, 0.5f);
            _verdict = new GUIStyle(GUI.skin.label) { fontSize = 15, fontStyle = FontStyle.Bold, wordWrap = true };
            var cardBg = new Texture2D(1, 1);
            cardBg.SetPixel(0, 0, new Color(1f, 1f, 1f, 0.06f));
            cardBg.Apply();
            _card = new GUIStyle(GUI.skin.box) { padding = new RectOffset(10, 10, 8, 8), margin = new RectOffset(0, 0, 6, 0) };
            _card.normal.background = cardBg;
            _badge = new GUIStyle(GUI.skin.label) { fontSize = 11, fontStyle = FontStyle.Bold, alignment = TextAnchor.MiddleCenter };
            _badge.normal.textColor = new Color(0.05f, 0.07f, 0.1f);
        }

        private static void Fill(Rect r, Color c)
        {
            var old = GUI.color;
            GUI.color = c;
            GUI.DrawTexture(r, Texture2D.whiteTexture);
            GUI.color = old;
        }

        private void MeterRow(string label, float frac, Color col)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(label, _small, GUILayout.Width(86));
            var r = GUILayoutUtility.GetRect(60, 12, GUILayout.ExpandWidth(true));
            r.y += 4;
            r.height = 10;
            Fill(r, Track);
            Fill(new Rect(r.x, r.y, r.width * Mathf.Clamp01(frac), r.height), col);
            GUILayout.Label($"{100 * frac:0}%", _small, GUILayout.Width(40));
            GUILayout.EndHorizontal();
        }

        /// <summary>How this end finishes after the call: one tile per end result (colour swatch and
        /// label over a big percentage, plus the difference from the compared card). Tiles have a fixed
        /// share of the card width, so the cards of a panel line up like a table.</summary>
        private void OddsRow(List<Panel.Seg> segs)
        {
            if (segs.Count == 0) return;
            var row = GUILayoutUtility.GetRect(60, 38, GUILayout.ExpandWidth(true));
            if (Event.current.type != EventType.Repaint) return;
            float cw = row.width / segs.Count;
            for (int i = 0; i < segs.Count; i++)
            {
                var s = segs[i];
                var cell = new Rect(row.x + i * cw, row.y + 4, cw - 6, row.height - 4);
                Fill(new Rect(cell.x, cell.y + 4, 8, 8), s.Color);
                GUI.Label(new Rect(cell.x + 11, cell.y, cell.width - 11, 16), s.Label, _tileLabel);
                int pv = s.Pct >= 0 ? s.Pct : Mathf.RoundToInt(100f * s.P);
                string txt = pv + "%";
                if (s.HasD)
                    txt += $" <size=12><color={s.DColor}>{(s.D > 0 ? "+" : "\u2212")}{Mathf.Abs(s.D)}</color></size>";
                GUI.Label(new Rect(cell.x, cell.y + 14, cell.width, 22), txt, _tileValue);
            }
        }

        /// <summary>One line for the AI's last call (its first card), used while coach cards are showing.</summary>
        public void DrawSummary(Panel p)
        {
            EnsureStyles();
            if (p.Cards.Count == 0) return;
            var c = p.Cards[0];
            var win = c.Win >= 0f ? $"  <color=#7ee787>(your win {100 * c.Win:0}%)</color>" : "";
            GUILayout.Label($"<color=#8b949e>AI's last call:</color> <b>{c.Headline}</b>{win}", _small);
        }

        public void Draw(Panel p, bool compact)
        {
            EnsureStyles();
            if (!string.IsNullOrEmpty(p.Title)) GUILayout.Label(p.Title, compact ? _h2 : _h1);
            if (!string.IsNullOrEmpty(p.Subtitle)) GUILayout.Label(p.Subtitle, _sub);
            if (!string.IsNullOrEmpty(p.Verdict))
            {
                _verdict.normal.textColor = p.VerdictColor;
                GUILayout.Label(p.Verdict, _verdict);
            }
            if (!string.IsNullOrEmpty(p.Note)) GUILayout.Label(p.Note, _text);
            foreach (var c in p.Cards)
            {
                GUILayout.BeginVertical(_card);
                GUILayout.BeginHorizontal();
                if (c.Rank > 0) GUILayout.Label(c.Rank + ".", _h2Line, GUILayout.Width(22));
                GUILayout.Label(c.Headline, _h2Line, GUILayout.MinWidth(60f), GUILayout.ExpandWidth(true));
                if (c.Tag == "best" || c.Tag == "better" || c.Tag == "yours")
                {
                    var tagText = c.Tag == "yours" ? "YOURS" : c.Tag == "better" ? "BETTER" : "BEST";
                    var col = c.Tag == "yours" ? new Color(0.55f, 0.7f, 1f) : new Color(0.25f, 0.73f, 0.31f);
                    var br = GUILayoutUtility.GetRect(58, 18, GUILayout.Width(58));
                    br.y += 3;
                    Fill(br, col);
                    GUI.Label(br, tagText, _badge);
                }
                if (c.Win >= 0f) GUILayout.Label($"<color=#7ee787>Win {100 * c.Win:0}%</color>", _h2Line, GUILayout.Width(84));
                GUILayout.EndHorizontal();
                if (c.Outcomes.Count > 0 && !compact) OddsRow(c.Outcomes);
                var detail = c.Detail;
                if (c.Make >= 0f && !compact) detail += $" · <b>makes it {100 * c.Make:0}%</b>";
                if (!string.IsNullOrEmpty(detail)) GUILayout.Label(detail, _small);
                if (!string.IsNullOrEmpty(c.Why)) GUILayout.Label(c.Why, _why);
                if (c.Apply != null && c.Hover && !compact)
                    GUILayout.Label("<color=#79c0ff>Click to load this call into your Shot Call controls</color>", _small);
                GUILayout.EndVertical();
                if (c.Apply != null)
                {
                    var r = GUILayoutUtility.GetLastRect();
                    var ev = Event.current;
                    if (ev.type == EventType.Repaint)
                    {
                        bool hov = r.Contains(ev.mousePosition);
                        if (hov) Fill(r, new Color(0.47f, 0.75f, 1f, 0.10f));
                        c.Hover = hov;       // read by the next frame's layout, so layout stays consistent
                    }
                    else if (ev.type == EventType.MouseDown && ev.button == 0 && r.Contains(ev.mousePosition))
                    {
                        OnApply?.Invoke(c);
                        ev.Use();
                    }
                }
            }
            foreach (var l in p.Lines) GUILayout.Label(l, _text);
            if (p.Buttons.Count > 0)
            {
                GUILayout.Space(4);
                GUILayout.BeginHorizontal();
                foreach (var b in p.Buttons)
                    if (GUILayout.Button(b.Key, GUILayout.Height(26))) OnAction?.Invoke(b.Value);
                GUILayout.EndHorizontal();
            }
        }
    }
}
