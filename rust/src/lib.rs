//! sFNX's front end: the OpenAI, Anthropic and Responses endpoints over the engine process.
pub mod anthropic;
pub mod config;
pub mod contract;
pub mod convert;
pub mod engine;
pub mod error;
pub mod http;
pub mod json;
pub mod literals;
pub mod mock;
pub mod monitor;
pub mod openai;
pub mod parser;
pub mod process;
pub mod profile;
pub mod reply;
pub mod responses;
pub mod server;
pub mod service;
pub mod state;
pub mod structured;
pub mod telemetry;
pub mod template;
pub mod tokenizer;
pub mod value;
pub mod vision;

#[cfg(feature = "python")]
mod python;
