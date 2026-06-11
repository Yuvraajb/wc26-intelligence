export interface TeamRanking {
  team: string;
  rank: number;
  elo: number;
  matches: number;
  form_pts5: number | null;
  last_match: string | null;
  attack: number | null;
  defense: number | null;
  attack_sd: number | null;
  defense_sd: number | null;
}

export interface SimTeam {
  team: string;
  group: string;
  elo: number;
  r32: number;
  r16: number;
  qf: number;
  sf: number;
  final: number;
  champion: number;
  third_place: number;
  exp_points: number;
  champion_mc_se: number;
  champion_ci95: [number, number];
  champion_param_sd?: number;
  champion_param_range?: [number, number];
  group_positions: number[];
}

export interface Simulation {
  generated_at: string;
  tournament: string;
  n_sims: number;
  posterior_draws?: number;
  teams: SimTeam[];
  finals: { teams: [string, string]; prob: number }[];
  group_fixtures: { group: string; home: string; away: string; probs: number[] }[];
}

export interface ModelMetric {
  accuracy: number;
  log_loss: number;
  brier: number;
  ece: number;
}

export interface MetricsArtifact {
  models: Record<string, ModelMetric>;
  stacking_weights: Record<string, number>;
  gnn_validation: Record<string, { arch: string; val_log_loss: number; best_epoch: number }>;
  best_gnn_arch: string;
  tuned_params: Record<string, Record<string, number>>;
  splits: {
    train_rows: number;
    test_rows: number;
    core_end: string;
    test_start: string;
    data_through: string;
  };
}

export type CalibrationArtifact = Record<
  string,
  Record<string, { predicted: number; observed: number; count: number }[]>
>;

export interface ShapArtifact {
  features: string[];
  classes: string[];
  mean_abs: number[][];
  overall: number[];
  dependence: Record<string, { values: number[]; shap_home_win: number[] }>;
  team_importance: Record<string, { feature: string; importance: number }[]>;
}

export interface EmbeddingTeam {
  team: string;
  elo: number;
  community: number;
  pca: [number, number];
  tsne: [number, number];
  umap?: [number, number];
}

export interface GraphArtifact {
  nodes: { id: string; elo: number; community: number; degree: number }[];
  links: { source: string; target: string; weight: number; matches: number }[];
}

export interface PosteriorStep {
  date: string;
  opponent: string;
  is_home: boolean;
  predicted_win_prob: number;
  actual: string;
  score: string;
  attack: number;
  attack_sd: number;
  defense: number;
  defense_sd: number;
  strength: number;
}

export interface BayesianPosterior {
  team: string;
  attack: number;
  attack_sd: number;
  defense: number;
  defense_sd: number;
  strength: number;
}

export interface Prediction {
  home_team: string;
  away_team: string;
  neutral: boolean;
  ensemble: number[];
  per_model: Record<string, number[]>;
  bayesian_ci: {
    probs: number[];
    ci_low: number[];
    ci_high: number[];
    expected_goals: [number, number];
  };
  score_grid: number[][];
  shap: { feature: string; value: number; shap: Record<string, number> }[];
  classes: string[];
}
