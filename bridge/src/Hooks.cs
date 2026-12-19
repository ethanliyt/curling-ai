using System;
using UnityEngine;

namespace CurlingBridge
{
    /// <summary>
    /// Static entry points called from IL injected into the game's assembly by
    /// tools/patcher. Signatures take <c>object</c> so the patch stays trivial.
    /// Every hook swallows its own exceptions: a bridge bug must never break the game.
    /// </summary>
    public static class Hooks
    {
        /// <summary>Injected at the end of <c>GameController.Start()</c>.</summary>
        public static void OnGameControllerStart(object gameController)
        {
            try
            {
                if (Bridge.Instance != null) return;
                var go = new GameObject("CurlingBridge");
                UnityEngine.Object.DontDestroyOnLoad(go);
                var bridge = go.AddComponent<Bridge>();
                bridge.Init((GameController)gameController);
            }
            catch (Exception e)
            {
                Debug.LogError("[CurlingBridge] failed to start: " + e);
            }
        }

        /// <summary>Injected at the end of <c>GameController.PlaceRockInHack()</c>.</summary>
        public static void OnRockInHack(object gameController)
        {
            try
            {
                if (Bridge.Instance != null) Bridge.Instance.OnRockInHack();
            }
            catch (Exception e)
            {
                Debug.LogError("[CurlingBridge] OnRockInHack: " + e);
            }
        }
    }
}
