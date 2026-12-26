//! HTTP/1.x as the server speaks it: one request a connection, bodies bounded, the client's hang-up noticed.
use crate::contract::Cancel;
use crate::error::Result;
use crate::value::J;
use std::io;
use std::net::TcpStream;

pub struct Request {
    pub method: String,
    /// As sent, the query included.
    pub target: String,
    /// In order; names as sent, values with each byte one character (Latin-1).
    pub headers: Vec<(String, String)>,
}

impl Request {
    pub fn header(&self, _name: &str) -> Option<&str> {
        todo!()
    }
    /// Without the query and a closing slash.
    pub fn path(&self) -> &str {
        todo!()
    }
    pub fn query(&self, _key: &str) -> Option<String> {
        todo!()
    }
}

/// One connection: its request, and the one answer.
pub struct Conn {
    pub request: Request,
    /// The status line has been sent.
    pub answered: bool,
}

impl Conn {
    /// Reads the request line and headers; None when there is no request to answer (or it was answered with a 400).
    pub fn accept(_stream: TcpStream) -> io::Result<Option<Conn>> {
        todo!()
    }
    pub fn body(&mut self) -> Result<Vec<u8>> {
        todo!()
    }
    pub fn json(&mut self, _status: u16, _body: &J, _headers: &[(&str, String)]) -> io::Result<()> {
        todo!()
    }
    pub fn bytes(&mut self, _status: u16, _headers: &[(&str, &str)], _body: &[u8]) -> io::Result<()> {
        todo!()
    }
    /// The headers of an event stream; then `send` each piece.
    pub fn start_events(&mut self) -> io::Result<()> {
        todo!()
    }
    pub fn send(&mut self, _piece: &[u8]) -> io::Result<()> {
        todo!()
    }
    /// Sets `cancel` within half a second of the client closing the connection, until the guard is dropped.
    pub fn watch(&self, _cancel: &Cancel) -> Watch {
        todo!()
    }
    /// Reads and drops a body nobody read, for at most five seconds, then closes.
    pub fn finish(self) {
        todo!()
    }
}

pub struct Watch {}
