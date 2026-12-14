use std::{net::{Ipv4Addr, SocketAddrV4, TcpListener}, path::Path, sync::{Mutex, OnceLock}, thread::JoinHandle};
use guandan_ai::init_neural_models;
use jni::{objects::{JClass, JString}, sys::{jboolean, jint, jstring}, JNIEnv};
use tokio::sync::oneshot;

struct Running { shutdown: oneshot::Sender<()>, thread: JoinHandle<()> }
static SERVER: OnceLock<Mutex<Option<Running>>> = OnceLock::new();
fn server() -> &'static Mutex<Option<Running>> { SERVER.get_or_init(|| Mutex::new(None)) }

fn start(path: &str, port: u16, lan: bool, seconds: u32) -> Result<(), String> {
    let mut current = server().lock().map_err(|e| e.to_string())?;
    if current.is_some() { return Err("服务已经在运行".into()); }
    let dir = Path::new(path);
    let (belief, value, policy) = (dir.join("belief_net.gbnn"), dir.join("value_net.gbnn"), dir.join("policy_net.gbnn"));
    let models = init_neural_models(Some(&belief), Some(&value), Some(&policy));
    if models.belief.is_none() || models.value.is_none() || models.policy.is_none() { return Err("模型加载失败，请检查三个模型文件的格式".into()); }
    let ip = if lan { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST };
    let listener = TcpListener::bind(SocketAddrV4::new(ip, port)).map_err(|e| format!("端口绑定失败: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    std::env::set_var("GUANDAM_BUDGET_MS", (seconds.clamp(1, 18) * 1000).to_string());
    let (tx, rx) = oneshot::channel();
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("runtime");
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("listener");
            let _ = axum_serve(listener, rx).await;
        });
    });
    *current = Some(Running { shutdown: tx, thread });
    Ok(())
}
async fn axum_serve(listener: tokio::net::TcpListener, shutdown: oneshot::Receiver<()>) -> std::io::Result<()> {
    guandan_server::serve(listener, shutdown).await
}

#[no_mangle]
pub extern "system" fn Java_com_guandambot_app_BotNative_start(mut env: JNIEnv, _class: JClass, path: JString, port: jint, lan: jboolean, seconds: jint) -> jstring {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let path: String = env.get_string(&path).map_err(|e| e.to_string())?.into();
        if !(1..=65535).contains(&port) { return Err("端口无效".into()); }
        start(&path, port as u16, lan != 0, seconds.max(1) as u32)
    }));
    let msg = match result { Ok(Ok(())) => String::new(), Ok(Err(e)) => e, Err(_) => "原生服务启动失败".into() };
    env.new_string(msg).expect("JNI string").into_raw()
}
#[no_mangle]
pub extern "system" fn Java_com_guandambot_app_BotNative_stop(_env: JNIEnv, _class: JClass) {
    if let Ok(mut guard) = server().lock() {
        if let Some(running) = guard.take() { let _ = running.shutdown.send(()); let _ = running.thread.join(); }
    }
}
