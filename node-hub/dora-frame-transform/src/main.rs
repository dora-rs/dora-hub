use dora_frame_transform::{Config, Engine};
use dora_node_api::{DoraArray, DoraNode, Event};
use eyre::Result;

fn main() -> Result<()> {
    let (mut node, mut events) = DoraNode::init_from_env()?;
    let wired = |name: &str| {
        node.node_config()
            .inputs
            .keys()
            .any(|id| id.as_str() == name)
    };
    let config = Config::read(node.id().as_ref(), wired("pose"), wired("tf"), |key| {
        std::env::var(key).ok()
    })?;
    let mut engine = Engine::new(config)?;
    let mut send = |port: &'static str, m, a| {
        node.send_output(port.into(), m, DoraArray::from(a))?;
        Ok(())
    };
    loop {
        engine.tick(&mut send)?;
        let event = match engine.timeout() {
            Some(d) => events.recv_timeout(d),
            None => events.recv(),
        };
        match event {
            Some(Event::Input { id, metadata, data }) => engine.input(
                id.as_str(),
                &metadata.parameters,
                data.as_array().as_ref(),
                &mut send,
            )?,
            Some(Event::Error(e)) if e.starts_with("Timeout event stream error:") => continue,
            Some(Event::Error(e)) => eyre::bail!("{e}"),
            None | Some(Event::Stop(_)) => break,
            // A single port closing must not discard clouds waiting on another.
            _ => {}
        }
    }
    engine.stop(&mut send)
}
