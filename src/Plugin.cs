// PotatoPets - stone statues of pets for Valheim, built with the hammer.
using System.Collections.Generic;
using System.Reflection;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using Jotunn.Managers;
using Jotunn.Utils;
using UnityEngine;

namespace PotatoPets
{
    // The statues are pieces: every player and the server need the mod (a server deletes pieces it doesn't know).
    [BepInPlugin(Id, "PotatoPets", Version)]
    [BepInDependency(Jotunn.Main.ModGuid)]
    [NetworkCompatibility(CompatibilityLevel.EveryoneMustHaveMod, VersionStrictness.Minor)]
    public class Plugin : BaseUnityPlugin
    {
        public const string Id = "potato.pets", Version = "1.0.0";

        // Test builds log what they do (Debug); releases don't.
        internal const bool TestBuild = false;

        internal const string Tag = "[PotatoPets]";

        internal static ManualLogSource Log;

        private void Awake()
        {
            Log = Logger;
            Assets.Dir = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Info.Location), "assets");
            AddTranslations();
            PrefabManager.OnVanillaPrefabsAvailable += AddPieces;
            new Harmony(Id).PatchAll(Assembly.GetExecutingAssembly());
        }

        internal static void Debug(string message)
        {
            if (TestBuild)
            {
                Log.LogInfo(message);
            }
        }

        private static void AddPieces()
        {
            PrefabManager.OnVanillaPrefabsAvailable -= AddPieces;
            try
            {
                Statues.Create();
            }
            catch (System.Exception e)
            {
                Log.LogError("Statues not added: " + e);
            }
        }

        private static void AddTranslations()
        {
            LocalizationManager.Instance.GetLocalization().AddTranslation("English", new Dictionary<string, string>
            {
                { "potatopets_tab", "Potato Pets" },
                { "piece_potatopets_dog_brown", "Pancho the Brave" },
                { "piece_potatopets_dog_brown_description", "Pancho, carved in brown stone, sitting tall and fearless." },
                { "piece_potatopets_dog_cream", "Pepper the Vigilant" },
                { "piece_potatopets_dog_cream_description", "Pepper, carved in pale stone, keeping watch over the hall." },
            });
        }
    }
}
