use dora_node_api::{DoraNode, Event, dora_core::config::NodeId};

fn main() -> eyre::Result<()> {
    let mut printed_error = String::new();
    loop {
        // `init_flexible`: when spawned by the daemon, use the assigned id from
        // DORA_NODE_CONFIG (so `hub: terminal-print` works under any node id, and
        // with multiple instances); fall back to the dynamic-node id
        // `terminal-print` when run standalone.
        match DoraNode::init_flexible(NodeId::from("terminal-print".to_string())) {
            Ok((node, mut events)) => {
                printed_error = String::new();
                println!("🔥 `terminal-print` connected to: {}", node.dataflow_id());

                while let Some(event) = events.recv() {
                    match event {
                        Event::Input {
                            id,
                            metadata: _,
                            data,
                        } => match <&str>::try_from(&data) {
                            Ok(received_string) => {
                                println!("Received id: {id}, data: {received_string}");
                            }
                            Err(_) => {
                                println!("Received id: {id}, data: {data:#?}");
                            }
                        },
                        _other => {}
                    }
                }
                // Waiting for the daemon to update ending of the dataflow.
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            Err(err) => {
                if err.to_string() == printed_error {
                    println!("{err:#?}");
                    println!("🕐 waiting for node `terminal-print` to be available...");
                    printed_error = err.to_string();
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    }
}
