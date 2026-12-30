import { useMemo } from "react";
import type { ModelInfo } from "@/bindings";
import { useModelStore } from "@/stores/modelStore";
import {
  catalogModelFor,
  groupModels,
  picksFor,
  type CatalogModel,
} from "@/lib/models/catalog";
import { makeGrading } from "@/lib/models/grading";
import { useMachineTier } from "./useMachineTier";

/**
 * The app's models joined to the catalog by repo, with the picks, groups and
 * grades for these languages on this machine. Shared by onboarding and the
 * Models page; only curated models the app can download are offered.
 */
export const useModelCatalog = (languages: string[]) => {
  const tier = useMachineTier();
  const infos = useModelStore((s) => s.models);

  const { offered, infoById } = useMemo(() => {
    const infoById = new Map<string, ModelInfo>();
    const offered: CatalogModel[] = [];
    for (const info of infos) {
      const model = catalogModelFor(info);
      if (!model?.curated || infoById.has(model.id)) continue;
      infoById.set(model.id, info);
      offered.push(model);
    }
    return { offered, infoById };
  }, [infos]);

  const infoFor = (model: CatalogModel) => infoById.get(model.id);

  // Keyed by the codes: callers may pass a new array every render.
  const langsKey = languages.join();
  const langs = useMemo(
    () => (langsKey ? langsKey.split(",") : []),
    [langsKey],
  );

  const picks = useMemo(
    () => picksFor(langs, (m) => infoById.has(m.id)),
    [langs, infoById],
  );

  const groups = useMemo(
    () => groupModels(langs, tier, offered, picks),
    [langs, tier, offered, picks],
  );

  const grading = useMemo(
    () => makeGrading(langs, tier, picks),
    [langs, tier, picks],
  );

  /** A catalog model for a ModelInfo id (the backend's), if it's offered. */
  const catalogFor = (infoId: string): CatalogModel | undefined =>
    offered.find((m) => infoFor(m)?.id === infoId);

  return { tier, offered, picks, groups, grading, infoFor, catalogFor };
};
