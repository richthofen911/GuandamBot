pub mod belief;
pub mod decomposer;
pub mod endgame;
pub mod evaluator;
pub mod features;
pub mod nn;
pub mod rollout;
pub mod search;
pub mod selfplay;

pub use belief::{BeliefModel, BeliefSummary};
pub use decomposer::{decompose_hand, HandPlan, PlanGroup};
pub use endgame::EndgameSolver;
pub use evaluator::{combo_name_cn, decide_fast, CandidateEval, DecideResponse, ThinkingReport};
pub use features::{
    encode_belief_features, encode_belief_target, encode_policy_features, encode_value_features,
    BELIEF_IN_DIM, BELIEF_OUT_DIM, BELIEF_SEQ_LEN, BELIEF_STATIC_DIM, BELIEF_STEP_DIM,
    POLICY_IN_DIM, POLICY_MAX_CANDS, VALUE_BASE_DIM, VALUE_IN_DIM,
};
pub use nn::{
    get_neural_models_summary, init_neural_models, init_opponent_neural_models,
    predict_belief_probs, predict_policy_logit, predict_state_value, set_thread_model_slot,
    set_thread_nn_enabled, MlpModel, ModelSlot, NeuralModels,
};
pub use rollout::{evaluate_state, evaluate_state_fast, fast_rollout_decision, rollout_to_value};
pub use search::{decide_with_search, SearchDecideResponse, SearchStats};
pub use selfplay::{
    generate_expert_dataset, generate_selfplay_dataset, run_paired_arena, run_paired_arena_vs,
    ArenaResult, ExpertGenStats,
};
