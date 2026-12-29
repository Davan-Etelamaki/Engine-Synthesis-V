// Composed ImageRoutesHandler and config DTOs owning image server, extension,
// prompt-assist, agent override/steering/skills, and upstream breaker state
// without process-global singletons or os.getenv reads.
module image_routes

import net.http
import server.image_agent
import server.infra
import server.prompt_assist

// ImageWatchdogOptions carries pre-resolved image engine watchdog options.
pub struct ImageWatchdogOptions {
pub:
	gen_timeout_ms i64
}

@[heap]
pub struct ImageRoutesHandler {
pub mut:
	image_state                        &ImageServerState                        = new_image_server_state()
	image_ext                          &ImageExtState                           = &ImageExtState{}
	infra_st                           &infra.ServerInfraState                  = unsafe { nil }
	prompt_assist_st                   &prompt_assist.PromptAssistState         = prompt_assist.new_prompt_assist_state()
	agent_overrides                    &image_agent.AgentStudioOverridesStore   = &image_agent.AgentStudioOverridesStore{}
	agent_steering                     &image_agent.AgentSteeringHub            = &image_agent.AgentSteeringHub{}
	agent_skills_lk                    &image_agent.ImageAgentSkillsLock        = &image_agent.ImageAgentSkillsLock{}
	upstream_breaker                   &image_agent.UpstreamAvailabilityTracker = &image_agent.UpstreamAvailabilityTracker{}
	opts                               ImageWatchdogOptions
	skills_cfg                         image_agent.AgentSkillsConfig
	scoped_auth_configured_fn          fn () bool                                            = unsafe { nil }
	scoped_auth_authorize_fn           fn (string, string) bool                              = unsafe { nil }
	handle_metrics_fn                  fn (http.Request, map[string]string) http.Response    = unsafe { nil }
	handle_image_assets_fn             fn (http.Request, map[string]string) http.Response    = unsafe { nil }
	handle_image_asset_upload_fn       fn (http.Request, map[string]string) http.Response    = unsafe { nil }
	handle_image_agent_commit_fn       fn (http.Request) http.Response                       = unsafe { nil }
	handle_image_agent_steer_fn        fn (http.Request) http.Response                       = unsafe { nil }
	handle_image_agent_skills_list_fn  fn (http.Request) http.Response                       = unsafe { nil }
	handle_image_agent_skills_save_fn  fn (http.Request) http.Response                       = unsafe { nil }
	handle_image_agent_skills_del_fn   fn (http.Request, string) http.Response               = unsafe { nil }
	handle_image_prompt_assist_fn      fn (http.Request) http.Response                       = unsafe { nil }
	handle_image_prompt_assist_stat_fn fn (http.Request) http.Response                       = unsafe { nil }
}

pub fn new_image_routes_handler(opts ImageWatchdogOptions, skills_cfg image_agent.AgentSkillsConfig) &ImageRoutesHandler {
	mut img_st := new_image_server_state()
	mut img_ext := &ImageExtState{}
	img_st.image_ext = img_ext
	mut st := &ImageRoutesHandler{
		image_state:      img_st
		image_ext:        img_ext
		prompt_assist_st: prompt_assist.new_prompt_assist_state()
		agent_overrides:  &image_agent.AgentStudioOverridesStore{}
		agent_steering:   &image_agent.AgentSteeringHub{}
		agent_skills_lk:  &image_agent.ImageAgentSkillsLock{}
		upstream_breaker: &image_agent.UpstreamAvailabilityTracker{}
		opts:             opts
		skills_cfg:       skills_cfg
	}
	if opts.gen_timeout_ms > 0 {
		set_image_gen_timeout_ms(mut st, opts.gen_timeout_ms) or {
			eprintln('[engine-synthesis] invalid image_gen_timeout_ms=${opts.gen_timeout_ms}: ${err}')
		}
	}
	return st
}
