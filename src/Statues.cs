// The pet statues: stone pieces made from the pets' models (tools/pet_bake.py), built with the hammer at the stonecutter.
// Saved in worlds: never rename the prefabs.
using System.Linq;
using Jotunn.Configs;
using Jotunn.Entities;
using Jotunn.Managers;
using UnityEngine;

namespace PotatoPets
{
    internal static class Statues
    {
        private struct Pet
        {
            internal string Prefab, Model, Title;
            internal int Stone;
        }

        // Life size (metres, sitting): the models are baked at their height.
        private static readonly Pet[] Pets =
        {
            new Pet { Prefab = "PotatoPets_DogBrown", Model = "dog_brown", Title = "dog_brown", Stone = 20 },
            new Pet { Prefab = "PotatoPets_DogCream", Model = "dog_cream", Title = "dog_cream", Stone = 20 },
        };

        internal static void Create()
        {
            foreach (Pet pet in Pets)
            {
                try
                {
                    Make(pet);
                }
                catch (System.Exception e)
                {
                    Plugin.Log.LogError(pet.Prefab + " not added: " + e);
                }
            }
        }

        private static void Make(Pet pet)
        {
            Mesh mesh = Assets.LoadMesh(pet.Model);
            if (!mesh)
            {
                Debug.LogWarning(Plugin.Tag + " The " + pet.Model + " model is missing; no " + pet.Prefab + ".");
                return;
            }
            CustomPiece custom = new CustomPiece(pet.Prefab, "stone_pillar", new PieceConfig
            {
                Name = "$piece_potatopets_" + pet.Title,
                Description = "$piece_potatopets_" + pet.Title + "_description",
                PieceTable = "Hammer",
                Category = "$potatopets_tab",
                CraftingStation = "piece_stonecutter",
                Requirements = new[] { new RequirementConfig("Stone", pet.Stone, 0, true) },
            });
            GameObject prefab = custom.PiecePrefab;
            if (!prefab)
            {
                Debug.LogWarning(Plugin.Tag + " stone_pillar not found; no " + pet.Prefab + ".");
                return;
            }
            PieceLook look = new PieceLook(pet.Model, 1f, 0f, "ironchest", null, 0f);
            // The pillar's own parts go (its pieces, snap points, colliders); the statue's model and one collider take
            // their place. Its WearNTear (stone place and break effects) stays, pointed at the statue.
            foreach (Transform child in prefab.transform.Cast<Transform>().ToList())
            {
                Object.DestroyImmediate(child.gameObject);
            }
            foreach (Collider c in prefab.GetComponents<Collider>())
            {
                Object.DestroyImmediate(c);
            }
            float height = mesh.bounds.max.y;
            GameObject body = new GameObject("New");
            body.layer = prefab.layer;
            body.transform.SetParent(prefab.transform, false);
            GameObject shape = new GameObject("model");
            shape.layer = prefab.layer;
            shape.transform.SetParent(body.transform, false);
            shape.AddComponent<MeshFilter>().sharedMesh = mesh;
            shape.AddComponent<MeshRenderer>().sharedMaterial = look.Material;
            MeshCollider col = shape.AddComponent<MeshCollider>();
            col.sharedMesh = mesh;
            col.convex = true;
            WearNTear wear = prefab.GetComponent<WearNTear>();
            if (wear)
            {
                wear.m_new = body;
                wear.m_worn = body;
                wear.m_broken = body;
                wear.m_wet = null;
                wear.m_fragmentRoots = null;
                // Centre of mass inside the statue, not at its foot (PotatoWright's stones: from the foot the game found
                // no support on a stone floor and broke them).
                wear.m_comOffset = new Vector3(0f, height / 2f, 0f);
                // Iron support rules, so it stands on wood floors too (stone needs 100 support, a wood floor gives at most
                // 100: PotatoWright 1.2.2's stones broke on wood).
                wear.m_materialType = WearNTear.MaterialType.Iron;
            }
            LODGroup lod = prefab.GetComponent<LODGroup>();
            if (lod) Object.DestroyImmediate(lod);
            Piece piece = prefab.GetComponent<Piece>();
            if (piece)
            {
                piece.m_comfort = 0;
                piece.m_groundOnly = false;
            }
            // On a ship it rides the deck: no support or weather wear there (Build On Ship gives pieces 0 support).
            prefab.AddComponent<ShipSteady>();
            if (piece)
            {
                Sprite icon = PieceIcons.FromRenderers(pet.Prefab, prefab, Quaternion.Euler(10f, 30f, 0f));
                if (icon) piece.m_icon = icon;
                Plugin.Debug("Statue " + pet.Prefab + ": " + mesh.vertexCount + " vertices, " + (mesh.triangles.Length / 3) + " triangles, height " + height.ToString("0.00") + " m, icon " + (bool)icon);
            }
            PieceManager.Instance.AddPiece(custom);
        }
    }
}
