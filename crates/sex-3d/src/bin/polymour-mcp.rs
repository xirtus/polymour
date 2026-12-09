// SPDX-License-Identifier: GPL-3.0-only
//! Standalone headless Polymour MCP server & CLI:
//!   polymour-mcp [scene.blend|.glb|.obj|.stl|.ply]
//! Speaks Model Context Protocol (JSON-RPC 2.0) over stdio so AI agents
//! (Claude, Cursor, Antigravity, etc.) can build, inspect, fracture, remesh,
//! UV-unwrap, wrangle, audit, and path-trace 3D scenes natively in Rust.
use sex_3d::{io, mcp::McpServer, scene::Scene};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("polymour-mcp 0.1.0 — Native Rust MCP Server for Polymour 3D");
        eprintln!("Usage: polymour-mcp [scene.blend|.glb|.obj|.stl|.ply]");
        return;
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("polymour-mcp 0.1.0");
        return;
    }

    let scene = if let Some(path) = args.first() {
        let fmt = io::Format::from_path(path).unwrap_or_else(|| {
            eprintln!("Unsupported scene format: {path}");
            std::process::exit(1);
        });
        let bytes = std::fs::read(path).unwrap_or_else(|e| {
            eprintln!("Failed to read {path}: {e}");
            std::process::exit(1);
        });
        let dir = Path::new(path)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let resolve = move |p: &str| std::fs::read(dir.join(p)).ok();
        io::import(&bytes, fmt, &resolve).unwrap_or_else(|e| {
            eprintln!("Failed to import {path}: {e}");
            std::process::exit(1);
        })
    } else {
        Scene::startup()
    };

    let mut server = McpServer::new(scene);
    if let Err(e) = server.run_stdio() {
        eprintln!("polymour-mcp stdio error: {e}");
        std::process::exit(1);
    }
}
