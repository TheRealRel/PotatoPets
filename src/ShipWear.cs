// On a ship (Build On Ship), the statues take no support or weather wear: Build On Ship's support rules gave PotatoWright's
// stone pieces 0 support and broke them on their first wear update (PotatoWright 1.2.3). On land the game's own support
// rules apply. Hits, the hammer and a destroyed ship still remove them. Only the game is patched, not Build On Ship.
using HarmonyLib;

namespace PotatoPets
{
    [HarmonyPatch(typeof(WearNTear), nameof(WearNTear.ApplyDamage))]
    internal static class ShipWear
    {
        [HarmonyPriority(Priority.First)]
        private static bool Prefix(WearNTear __instance, HitData hitData, ref bool __result)
        {
            if (hitData != null || __instance == null || !ShipSteady.On(__instance))
            {
                return true;
            }
            __result = false;
            return false;
        }
    }

    [HarmonyPatch(typeof(WearNTear), nameof(WearNTear.UpdateWear))]
    internal static class ShipSupportOff
    {
        [HarmonyPriority(Priority.Last)]
        private static void Prefix(WearNTear __instance)
        {
            if (__instance != null && __instance.m_noSupportWear && ShipSteady.On(__instance))
            {
                __instance.m_noSupportWear = false;
            }
        }
    }

    // Steady only while on a ship: parented to it, or marked by Build On Ship while the ship still loads.
    public sealed class ShipSteady : UnityEngine.MonoBehaviour
    {
        private static readonly int ShipParentKey = "ShipBuild_ParentUUID".GetStableHashCode();

        internal static bool On(WearNTear wear)
        {
            if (wear.GetComponent<ShipSteady>() == null) return false;
            if (wear.GetComponentInParent<Ship>() != null) return true;
            ZNetView nview = wear.GetComponent<ZNetView>();
            return nview != null && nview.IsValid() && !string.IsNullOrEmpty(nview.GetZDO().GetString(ShipParentKey));
        }
    }
}
